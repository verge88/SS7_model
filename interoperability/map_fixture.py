"""Fixed synthetic MAP v3 fixtures for the isolated SCCP lab only.

No real EIR, device identities, subscribers or operator endpoints. The service
accepts one fixture and returns one constant test value. ASN.1 BER validated
with pycrate; no claim of a complete MAP/TCAP implementation.
"""
import threading
from pycrate_asn1dir import TCAP_MAPv2v3

MODEL=TCAP_MAPv2v3.TCAP_MAP_Messages.TCAP_MAP_Message
LOCK=threading.Lock()
# The two dialogue portions carry the structured dialogue abstract syntax
# and equipment-management application context version 3.
DIALOGUE_OID=bytes.fromhex("060700118605010101")
CONTEXT=bytes.fromhex("a109060704000001000d03")
# Deliberately fictitious identifier; fixture is never sent outside this lab.
ARG=bytes.fromhex("300e040800000000000000f003020680")
RES=bytes.fromhex("30030a0100")

def tlv(tag,data):
    if len(data)>=128: raise ValueError("fixture exceeds short BER length")
    return bytes((tag,len(data)))+data

def dialogue(response=False):
    version=bytes.fromhex("80020780")
    acceptance=bytes.fromhex("a203020100a305a103020100") if response else b""
    apdu=tlv(0x61 if response else 0x60,version+CONTEXT+acceptance)
    return tlv(0x6b,tlv(0x28,DIALOGUE_OID+tlv(0xa0,apdu)))

def begin(ident):
    invoke=tlv(0xa1,bytes.fromhex("02010102012b")+ARG)
    return tlv(0x62,tlv(0x48,ident.to_bytes(4,"big"))+dialogue()+tlv(0x6c,invoke))

def end(ident):
    result=tlv(0xa2,bytes.fromhex("020101")+tlv(0x30,bytes.fromhex("02012b")+RES))
    return tlv(0x64,tlv(0x49,ident.to_bytes(4,"big"))+dialogue(True)+tlv(0x6c,result))

def validate(raw,response=False):
    expected="end" if response else "begin"
    # Restrict the responder to the one lab fixture, not arbitrary MAP queries.
    if len(raw)<8 or raw[2:4]!=(b"\x49\x04" if response else b"\x48\x04"):
        raise ValueError("transaction identity encoding")
    ident=int.from_bytes(raw[4:8],"big")
    if raw!=(end(ident) if response else begin(ident)):
        raise ValueError("unexpected MAP fixture")
    with LOCK:
        MODEL.from_ber(raw)
        kind,val=MODEL.get_val()
        if kind!=expected: raise ValueError("TCAP dialogue type")
        if val["dtid" if response else "otid"]!=ident.to_bytes(4,"big"):
            raise ValueError("TCAP transaction identity")
        # Inspect the actual decoded component and require the expected opcode.
        component=val["components"][0]
        if component[0]!="basicROS": raise ValueError("component family")
        name,body=component[1]
        if name!=("returnResult" if response else "invoke"):
            # pycrate releases may use returnResultLast instead of returnResult.
            if not (response and name=="returnResultLast"):
                raise ValueError("component type: "+name)
        if body["invokeId"]!=("present",1): raise ValueError("invoke identity")
        opcode=body["result"]["opcode"] if response else body["opcode"]
        if opcode!=("local",43): raise ValueError("operation")
        # Require the known argument/result to have been resolved by the ASN.1
        # open type machinery, rather than only a generic BER decode.
        param=body["result"]["result"] if response else body["argument"]
        if not (isinstance(param,tuple) and isinstance(param[1],dict)):
            raise ValueError("MAP open type not resolved")
        if response:
            if "equipmentStatus" not in param[1]: raise ValueError("equipmentStatus absent")
        else:
            if "imei" not in param[1] or "requestedEquipmentInfo" not in param[1]:
                raise ValueError("MAP argument absent")
    return ident

def self_test():
    for value in (1,256,65536):
        assert validate(begin(value))==value
        assert validate(end(value),True)==value

if __name__=="__main__":
    self_test()
    print("MAP/TCAP ASN.1 preflight passed")
