import json
from sweep import cli, remote, run, out, log
status = json.loads(cli("gpu","up","--gpu","H100","--count","8","--hours","1","--image","sl-probe-torch211","--label","hyperradius-eta1-s0-lr0275-step977","--json"))
lease = status["id"]
log(f"Lease {lease}")
try:
    status=json.loads(cli("gpu","status",lease,"--json"))
    assert status["gpu_count"]==8 and status["gpu_type"]=="H100"
    cli("gpu","push",lease,str(out/"train-hyperradius.py"),"/workspace/train.py")
    cli("gpu","push",lease,"work/run-hyperradius.sh","/workspace/run-one.sh")
    result=run(lease,status["artifact_dir"],"hyperradius","0.0275",0)
    assert result["ok"]
    log(str(result))
finally:
    cli("gpu","down",lease)
    log(f"Released {lease}")
