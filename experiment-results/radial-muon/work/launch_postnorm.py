import json
from sweep import cli, remote, run, out, log
status = json.loads(cli("gpu","up","--gpu","H100","--count","8","--hours","1","--image","sl-probe-torch211","--label","postnorm-rawQ-s0-lr0275-switch975-stage","--json"))
lease = status["id"]
log(f"Lease {lease}")
try:
    status=json.loads(cli("gpu","status",lease,"--json"))
    assert status["gpu_count"]==8 and status["gpu_type"]=="H100"
    cli("gpu","push",lease,str(out/"train-postnorm.py"),"/workspace/train.py")
    cli("gpu","push",lease,"work/run-postnorm.sh","/workspace/run-one.sh")
    result=run(lease,status["artifact_dir"],"postnorm","0.0275",0)
    assert result["ok"]
    log(str(result))
finally:
    cli("gpu","down",lease)
    log(f"Released {lease}")
