/* Local laboratory SCCP transport adapter; application logic in lab.py. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <poll.h>
#include <time.h>
#include <osmocom/core/select.h>
#include <osmocom/core/msgb.h>
#include <osmocom/core/application.h>
#include <osmocom/core/logging.h>
#include <osmocom/core/utils.h>
#include <osmocom/core/stats.h>
#include <osmocom/core/rate_ctr.h>
#include <osmocom/sigtran/osmo_ss7.h>
#include <osmocom/sigtran/sccp_sap.h>
#include <osmocom/sigtran/sccp_helpers.h>

static struct osmo_sccp_user *users[256];
static const struct log_info log_info = {0};

static int rx(struct osmo_prim_hdr *oph, void *arg)
{
    struct osmo_scu_prim *prim = (struct osmo_scu_prim *)oph;
    if (OSMO_PRIM_HDR(oph) == OSMO_PRIM(OSMO_SCU_PRIM_N_UNITDATA, PRIM_OP_INDICATION)) {
        const uint8_t *d = msgb_l2(oph->msg);
        unsigned len = msgb_l2len(oph->msg);
        printf("RX %u %u %u ", prim->u.unitdata.calling_addr.pc,
               prim->u.unitdata.calling_addr.ssn, prim->u.unitdata.called_addr.ssn);
        for (unsigned i=0; i<len; i++) printf("%02x", d[i]);
        puts("");
    }
    msgb_free(oph->msg);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 3) return 2;
    unsigned pc = atoi(argv[1]);
    if (pc != 1 && pc != 2 && pc != 3) return 2;
    char ip[32];
    snprintf(ip,sizeof ip,"127.0.0.%u",pc+1);
    setvbuf(stdin,NULL,_IONBF,0);
    setvbuf(stdout,NULL,_IOLBF,0);
    void *ctx=talloc_named_const(NULL,1,"lab");
    msgb_talloc_ctx_init(ctx,0);
    osmo_init_logging2(ctx,&log_info);
    osmo_stats_init(ctx);
    rate_ctr_init(ctx);
    if(osmo_ss7_init()!=0) return 3;
    struct osmo_sccp_instance *sccp=osmo_sccp_simple_client(ctx,"kie-lab",pc,
        OSMO_SS7_ASP_PROT_M3UA,0,ip,2905,"127.0.0.1");
    if(!sccp) return 4;
    users[201]=osmo_sccp_user_bind(sccp,"lab-baseline",rx,201);
    if(atoi(argv[2])) users[200]=osmo_sccp_user_bind(sccp,"lab-kie",rx,200);
    if(!users[201] || (atoi(argv[2]) && !users[200])) return 5;
    /* The helper starts M3UA asynchronously; do not allow any SCCP data
     * until both the application server and ASP are active. */
    struct osmo_ss7_instance *ss7=osmo_sccp_get_ss7(sccp);
    struct osmo_ss7_as *as=osmo_ss7_as_find_by_proto(ss7,OSMO_SS7_ASP_PROT_M3UA);
    if(!as) return 6;
    struct osmo_ss7_asp *asp=osmo_ss7_asp_find_by_proto(as,OSMO_SS7_ASP_PROT_M3UA);
    if(!asp) return 7;
    struct timespec begin, now;
    clock_gettime(CLOCK_MONOTONIC,&begin);
    while(!osmo_ss7_as_active(as) || !osmo_ss7_asp_active(asp)){
        osmo_select_main(1);
        usleep(1000);
        clock_gettime(CLOCK_MONOTONIC,&now);
        if(now.tv_sec-begin.tv_sec>=8){
            fprintf(stderr,"M3UA readiness timeout: PC=%u AS=%d ASP=%d\n",
                    pc,osmo_ss7_as_active(as),osmo_ss7_asp_active(asp));
            return 8;
        }
    }
    fprintf(stderr,"M3UA AS/ASP ACTIVE for PC=%u\n",pc);
    puts("READY");
    struct pollfd fd={.fd=STDIN_FILENO,.events=POLLIN};
    char line[2048], hex[1024];
    uint8_t data[512];
    while(1){
        osmo_select_main(1);
        if(poll(&fd,1,1)>0){
            if(!fgets(line,sizeof line,stdin)) break;
            unsigned dest,src,dst;
            if(sscanf(line,"%u %u %u %1023s",&dest,&src,&dst,hex)!=4 ||
               dest<1 || dest>3 || src>255 || dst>255 || !users[src] ||
               strlen(hex)%2 || strlen(hex)/2>sizeof data){
                puts("TXERR invalid command");continue;
            }
            unsigned len=strlen(hex)/2;
            for(unsigned i=0;i<len;i++){unsigned v=0; sscanf(hex+2*i,"%2x",&v);data[i]=v;}
            struct osmo_sccp_addr a,b;
            osmo_sccp_make_addr_pc_ssn(&a,pc,src);
            osmo_sccp_make_addr_pc_ssn(&b,dest,dst);
            int ret=osmo_sccp_tx_unitdata(users[src],&a,&b,data,len);
            if(ret<0) { fprintf(stderr,"TXERR pc=%u dest=%u ssn=%u/%u len=%u rc=%d AS=%d ASP=%d\n",pc,dest,src,dst,len,ret,osmo_ss7_as_active(as),osmo_ss7_asp_active(asp)); printf("TXERR %d\n",ret); }
        }
    }
    return 0;
}
