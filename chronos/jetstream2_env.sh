# Environment for the class Jetstream2 GPU. Sourced by run_jetstream2*.sh from the repository root.
# torch is preinstalled in ~/env and shared, so it is not reinstalled. A local .venv borrows ~/env's packages
# through a .pth file; our pinned versions install into .venv only, so the shared ~/env is not changed.
BASE=${CLASS_ENV:-$HOME/env}/bin/python
[ -d .venv ] || "$BASE" -m venv .venv
"$BASE" -c "import site; print(site.getsitepackages()[0])" > "$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')/class_env.pth"
source .venv/bin/activate
pip install -q -r requirements.txt
python -c "import torch, pandas; assert torch.cuda.is_available(), 'no GPU found'; print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__, '| pandas', pandas.__version__)"
mkdir -p chronos/results
{ date; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; python --version; pip freeze; } > chronos/results/environment_jetstream2.txt
