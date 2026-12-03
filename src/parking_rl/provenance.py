"""Content identities shared by checkpoints and evaluation reports."""
import hashlib
import json
from pathlib import Path


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def policy_sha256(model):
    digest=hashlib.sha256()
    for name,tensor in sorted(model.policy.state_dict().items()):
        array=tensor.detach().cpu().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def save_checkpoint(model,path,config,curriculum):
    path=Path(path).with_suffix('.zip')
    pending=path.with_name(path.stem+'.pending.zip')
    model.save(pending)
    pending.replace(path)
    metadata={'checkpoint_sha256':file_sha256(path),'policy_sha256':policy_sha256(model),
              'environment_steps':model.num_timesteps,'effective_config':config.to_dict(),
              'curriculum':dict(curriculum)}
    sidecar=path.with_suffix('.state.json')
    temporary=sidecar.with_suffix('.pending')
    temporary.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    temporary.replace(sidecar)
    return metadata
