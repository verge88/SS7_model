"""Resumable, rate-limited preservation of original GitHub Actions ZIPs.

No source artifacts, logs, tags or release assets are deleted or overwritten.
Archives live in Releases in the SAME repository. The original source SHA is
recorded in each manifest; new archival tags point to the default branch.
"""
from __future__ import annotations
import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict

REPO = os.environ["REPO"]
ROOT = "https://api.github.com/repos/" + REPO
TOKEN = os.environ["GH_TOKEN"]
DEFAULT_BRANCH = os.environ.get("DEFAULT_BRANCH", "main")
DEADLINE = time.monotonic() + 48 * 60
MAX_ITEMS = 120
MIN_REMAINING = 100
MAX_API_REQUESTS = 850
# GitHub recommends at least a second between mutating requests.
LAST_WRITE = 0.0
REMAINING = None
RESET = None
STATS = Counter()
ERRORS = []
CACHE = {}
RELEASE_PATTERN = re.compile(r"^actions-archive-(\d+)(?:-part-(\d+))?$")

class Deferred(Exception):
    pass

class APIError(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(f"HTTP {status}: {message[:300]}")

class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        observe(headers)  # Account for the API response before following the ZIP redirect.
        old = urllib.parse.urlsplit(req.full_url)
        new = urllib.parse.urlsplit(newurl)
        if new.scheme != "https":
            raise RuntimeError("non-HTTPS redirect rejected")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected and old.netloc != new.netloc:
            for name in ("Authorization", "X-Github-Api-Version"):
                redirected.remove_header(name)
        return redirected

OPENER = urllib.request.build_opener(SafeRedirect())

def budget():
    if time.monotonic() >= DEADLINE:
        raise Deferred("time budget reached")
    if STATS["api_requests"] >= MAX_API_REQUESTS:
        raise Deferred("local API request budget reached")
    if REMAINING is not None and REMAINING < MIN_REMAINING:
        raise Deferred(f"API budget reserve reached ({REMAINING} remaining, reset {RESET})")
    if STATS["new_items"] >= MAX_ITEMS:
        raise Deferred("batch item limit reached")

def observe(headers):
    global REMAINING, RESET
    if headers.get("X-RateLimit-Remaining") is not None:
        REMAINING = int(headers["X-RateLimit-Remaining"])
    if headers.get("X-RateLimit-Reset") is not None:
        RESET = int(headers["X-RateLimit-Reset"])

def call(url, method="GET", body=None, upload=None, output=None, binary=False):
    """Retry reads, never blindly retry mutating requests after ambiguous failures."""
    global LAST_WRITE
    host = urllib.parse.urlsplit(url)
    assert host.scheme == "https" and host.netloc in ("api.github.com","uploads.github.com")
    attempts = 4 if method == "GET" else 1
    for attempt in range(attempts):
        budget()
        if method != "GET":
            time.sleep(max(0., 1.1 - (time.monotonic() - LAST_WRITE)))
            LAST_WRITE = time.monotonic()
        headers = {"Accept":"application/octet-stream" if binary else "application/vnd.github+json",
                   "Authorization":"Bearer "+TOKEN, "X-GitHub-Api-Version":"2022-11-28",
                   "User-Agent":"SS7-experiment-preservation"}
        stream = None
        try:
            if upload is not None:
                stream = upload.open("rb")
                data = stream
                headers["Content-Type"]="application/octet-stream"
                headers["Content-Length"]=str(upload.stat().st_size)
            elif body is not None:
                data = json.dumps(body).encode()
                headers["Content-Type"]="application/json"
            else:
                data = None
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            STATS["api_requests"] += 1
            with OPENER.open(req, timeout=180) as resp:
                observe(resp.headers)
                if output is not None:
                    with output.open("wb") as target:
                        shutil.copyfileobj(resp,target, length=1024*1024)
                    return None, resp.headers
                return json.load(resp), resp.headers
        except urllib.error.HTTPError as e:
            observe(e.headers)
            message = e.read(4096).decode(errors="replace")
            lower = message.lower()
            limited = e.code == 429 or (e.code == 403 and
                (REMAINING == 0 or "rate limit" in lower or "retry-after" in e.headers))
            if limited:
                # A primary limit is handled by the next scheduled batch.
                if REMAINING == 0:
                    raise Deferred(f"primary API limit reached; reset {RESET}") from None
                retry = e.headers.get("Retry-After")
                delay = max(60 * 2**attempt, int(retry) if retry and retry.isdigit() else 0)
                if method != "GET" or attempt+1 == attempts or time.monotonic()+delay >= DEADLINE:
                    raise Deferred(f"secondary rate limit; retry in next scheduled batch (at least {delay}s)") from None
                print("RATE_LIMIT_WAIT",delay,flush=True)
                time.sleep(delay)
                continue
            if method == "GET" and e.code in (500,502,503,504) and attempt+1 < attempts:
                time.sleep(2**(attempt+1))
                continue
            try:
                message = json.loads(message).get("message","request failed")
            except (ValueError,AttributeError):
                message = "request failed"
            raise APIError(e.code,message) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if method == "GET" and attempt+1 < attempts:
                time.sleep(2**(attempt+1))
                continue
            raise RuntimeError("network failure: "+type(e).__name__) from None
        finally:
            if stream is not None:
                stream.close()
    raise RuntimeError("request retries exhausted")

def api(path, **kw):
    return call(ROOT+"/"+path, **kw)[0]

def pages(path,key=None):
    url=ROOT+"/"+path
    result=[]
    while url:
        data, headers = call(url)
        result.extend(data[key] if key else data)
        match=re.search(r'<([^>]+)>;\s*rel="next"',headers.get("Link",""))
        url=match.group(1) if match else None
    return result

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def assets_for(rel):
    return {a["name"]:a for a in pages(f"releases/{rel['id']}/assets?per_page=100")}

def release(tag,run,create=False):
    if tag in CACHE and (CACHE[tag][0] is not None or not create):
        return CACHE[tag]
    try:
        rel=api("releases/tags/"+urllib.parse.quote(tag,safe=""))
    except APIError as e:
        if e.status!=404:
            raise
        if not create:
            CACHE[tag]=(None,{})
            return CACHE[tag]
        note=("Preserved original Actions output. Source run: "+run["html_url"]+
              " | Exact source commit: "+run["head_sha"]+
              " | Conclusion: "+str(run.get("conclusion"))+
              ". Archive tag points to the default branch, not necessarily the source commit. "
              "ZIPs are data, not trusted executables.")
        rel=api("releases",method="POST",body={
            "tag_name":tag,"target_commitish":DEFAULT_BRANCH,
            "name":f"Experiment archive {run['id']} ({tag})","body":note,
            "draft":False,"prerelease":False,"make_latest":"false"})
        STATS["new_releases"]+=1
        CACHE[tag]=(rel,{})
        return CACHE[tag]
    CACHE[tag]=(rel,assets_for(rel))
    return CACHE[tag]

def checked(asset):
    return bool(asset and asset.get("state")=="uploaded" and asset.get("size",0)>0)

def stored(assets,stem,obj):
    m=assets.get(stem+".json")
    if not checked(m):
        return False
    direct=assets.get(stem+".zip")
    if checked(direct):
        expected=obj.get("digest")
        actual=direct.get("digest")
        if expected and actual and expected!=actual:
            raise RuntimeError("existing archived ZIP digest mismatch; retained without overwrite")
        if obj.get("size_in_bytes") and direct["size"]!=obj["size_in_bytes"]:
            raise RuntimeError("existing archived ZIP size mismatch; retained without overwrite")
        return True
    parts=sorted((name,v) for name,v in assets.items() if name.startswith(stem+".zip.part-"))
    if parts and all(checked(v) and name==f"{stem}.zip.part-{i:04d}" for i,(name,v) in enumerate(parts)):
        if not obj.get("size_in_bytes") or sum(v["size"] for _,v in parts)==obj["size_in_bytes"]:
            return True
    raise RuntimeError("existing manifest lacks complete payload; retained without overwrite")

def verify_remote(asset,path,sha,tmp):
    if not checked(asset) or asset["size"]!=path.stat().st_size:
        raise RuntimeError("uploaded asset state/size mismatch; no overwrite")
    if asset.get("digest"):
        if asset["digest"]!="sha256:"+sha:
            raise RuntimeError("uploaded asset SHA256 mismatch; no overwrite")
    else:
        check=tmp/"verify-download"
        try:
            api(f"releases/assets/{asset['id']}",output=check,binary=True)
            if digest(check)!=sha:
                raise RuntimeError("downloaded asset SHA256 mismatch; no overwrite")
        finally:
            check.unlink(missing_ok=True)

def upload(path,rel,assets,tmp):
    sha=digest(path)
    existing=assets.get(path.name)
    if existing is None:
        url=rel["upload_url"].split("{",1)[0]+"?"+urllib.parse.urlencode({"name":path.name})
        try:
            asset,_=call(url,method="POST",upload=path)
        except Deferred:
            raise
        except (APIError,RuntimeError) as e:
            # An ambiguous upload may have succeeded. Refresh once, never clobber.
            if isinstance(e,APIError) and e.status in (401,403):
                raise
            assets.update(assets_for(rel))
            asset=assets.get(path.name)
            if asset is None:
                raise
        assets[path.name]=asset
        STATS["uploaded_assets"]+=1
    verify_remote(assets[path.name],path,sha,tmp)
    return {"name":path.name,"size":path.stat().st_size,"sha256":sha}

def choose_release(run,stem,obj):
    # Existing tags are reused. Roll over before the release asset limit.
    # Scan all extant parts so reruns cannot duplicate a completed archive.
    candidates=[];idx=1
    while True:
        tag=f"actions-archive-{run['id']}"+(f"-part-{idx:03d}" if idx>1 else "")
        rel,assets=release(tag,run)
        if rel is None:
            candidates.append((tag,rel,assets))
            break
        if stored(assets,stem,obj):
            return tag,rel,assets,True
        if any(name.startswith(stem+".") for name in assets):
            return tag,rel,assets,False
        candidates.append((tag,rel,assets));idx+=1
    expected=obj.get("size_in_bytes") or 0
    needed=2 if expected<2*1024**3 else (expected+1024**3-1)//(1024**3)+1
    for tag,rel,assets in candidates:
        if len(assets)+needed<=950:
            if rel is None:
                rel,assets=release(tag,run,create=True)
            return tag,rel,assets,False
    raise RuntimeError("artifact too large for release asset capacity")

def preserve(run,obj,kind):
    budget()
    aid=obj["id"] if kind=="artifact" else run["id"]
    stem=f"{kind}-{aid}"
    tag,rel,assets,done=choose_release(run,stem,obj)
    if done:
        STATS["already_archived"]+=1
        return
    endpoint=f"actions/artifacts/{aid}/zip" if kind=="artifact" else f"actions/runs/{aid}/logs"
    with tempfile.TemporaryDirectory() as td:
        tmp=pathlib.Path(td)
        original=tmp/(stem+".zip")
        expected=obj.get("size_in_bytes",0)
        if expected and shutil.disk_usage(tmp).free<expected+2*1024**3:
            raise RuntimeError("insufficient temporary disk")
        # Actions ZIP/log endpoints return a signed redirect with JSON Accept.
        # Only the release-asset download endpoint requires octet-stream Accept.
        api(endpoint,output=original)
        if not zipfile.is_zipfile(original):
            raise RuntimeError("source is not a ZIP")
        checksum=digest(original);size=original.stat().st_size
        if kind=="artifact":
            if obj.get("digest") and obj["digest"]!="sha256:"+checksum:
                raise RuntimeError("source ZIP checksum differs from Actions digest")
            if expected and expected!=size:
                raise RuntimeError("source ZIP size differs from Actions size")
        uploaded=[]
        if size>=2*1024**3:
            with original.open("rb") as src:
                i=0
                while True:
                    part=tmp/f"{stem}.zip.part-{i:04d}"
                    with part.open("wb") as dest:
                        remaining=1024**3
                        while remaining:
                            chunk=src.read(min(remaining,8*1024**2))
                            if not chunk:break
                            dest.write(chunk);remaining-=len(chunk)
                    if not part.stat().st_size:
                        part.unlink();break
                    uploaded.append(upload(part,rel,assets,tmp));part.unlink();i+=1
        else:
            uploaded.append(upload(original,rel,assets,tmp))
        info={"repository":REPO,"run_id":run["id"],"run_attempt":run.get("run_attempt"),
              "workflow":run["name"],"workflow_path":run.get("path"),"head_sha":run["head_sha"],
              "head_branch":run.get("head_branch"),"conclusion":run.get("conclusion"),
              "run_url":run["html_url"],"run_created_at":run.get("created_at"),
              "archive_kind":kind,"original_name":obj.get("name"),
              "artifact_id":aid if kind=="artifact" else None,
              "source_created_at":obj.get("created_at"),"source_expires_at":obj.get("expires_at"),
              "source_digest":obj.get("digest"),"zip_size":size,"zip_sha256":checksum,
              "release_tag":tag,"assets":uploaded,"archived_at":dt.datetime.now(dt.timezone.utc).isoformat()}
        manifest=tmp/(stem+".json")
        manifest.write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        upload(manifest,rel,assets,tmp)
        STATS["archived_"+kind]+=1
        STATS["new_items"]+=1
        print("ARCHIVED",tag,stem,checksum,flush=True)

def main():
    status="complete"
    try:
        artifacts=pages("actions/artifacts?per_page=100","artifacts")
        runs=pages("actions/runs?per_page=100","workflow_runs")
        eligible={r["id"]:r for r in runs if r["status"]=="completed"
                  and r["name"]!="Archive experiment results"
                  and r.get("path")!=".github/workflows/archive-results.yml"
                  and (r.get("head_repository") or {}).get("full_name")==REPO
                  and r.get("event") not in ("pull_request","pull_request_target")}
        available=[]
        for a in artifacts:
            rid=(a.get("workflow_run") or {}).get("id")
            if a.get("expired"):
                STATS["source_expired"]+=1
            elif rid in eligible:
                available.append((eligible[rid],a))
            else:
                STATS["excluded_or_unfinished_artifacts"]+=1
        # Globally earliest expiry first, even across run groups.
        available.sort(key=lambda pair:(pair[1].get("expires_at") or "9999",pair[1]["id"]))
        STATS["eligible_artifacts"]=len(available)
        STATS["eligible_runs"]=len(eligible)
        print("INVENTORY",len(artifacts),"eligible",len(available),"runs",len(eligible),flush=True)
        for run,a in available:
            try:
                preserve(run,a,"artifact")
            except Deferred:
                raise
            except APIError as e:
                if e.status in (401,403,415):
                    raise  # permissions error must not trigger thousands of attempts
                if e.status in (404,410):
                    STATS["source_unavailable"]+=1
                ERRORS.append(f"artifact {a['id']}: {e}")
                print("ERROR",ERRORS[-1],flush=True)
            except Exception as e:
                ERRORS.append(f"artifact {a['id']}: {e}")
                print("ERROR",ERRORS[-1],flush=True)
        # Do not delay expiring experiment files for log archives.
        for run in sorted(eligible.values(),key=lambda r:r["created_at"]):
            try:
                preserve(run,run,"logs")
            except Deferred:
                raise
            except APIError as e:
                if e.status in (401,403,415):raise
                if e.status in (404,410):
                    STATS["unavailable_logs"]+=1
                else:
                    ERRORS.append(f"logs {run['id']}: {e}")
                    print("ERROR",ERRORS[-1],flush=True)
            except Exception as e:
                ERRORS.append(f"logs {run['id']}: {e}")
                print("ERROR",ERRORS[-1],flush=True)
    except Deferred as e:
        status="partial_budget"
        print("DEFERRED",str(e),flush=True)
        STATS["deferred_batches"]+=1
    except Exception as e:
        status="failed"
        ERRORS.append(str(e))
        print("ERROR",str(e),flush=True)
    if ERRORS:status="failed"
    report={"status":status,"stats":dict(STATS),"api_remaining":REMAINING,"errors":ERRORS}
    pathlib.Path("archive-status.json").write_text(json.dumps(report,indent=2)+"\n")
    print("SUMMARY",json.dumps(report),flush=True)
    with open(os.environ["GITHUB_STEP_SUMMARY"],"a") as out:
        out.write("## Archive batch: "+status+"\n\n")
        out.write("\n".join(f"- {k}: {v}" for k,v in sorted(STATS.items()))+"\n")
        out.write(f"\nAPI remaining: {REMAINING}\nErrors: {len(ERRORS)}\n")
        if status=="partial_budget":
            out.write("\n**Not a complete backup.** Remaining items are eligible for the next scheduled batch.\n")
        for e in ERRORS[:100]:out.write("- "+e.replace("\n"," ")+"\n")
    if ERRORS:raise SystemExit(1)

if __name__=="__main__":
    main()
