# 集群公用环境（tools/cluster/ 的脚本与 sbatch 作业都 source 它）。
# 站点相关的路径不写进仓库，放在 ~/.config/alphadefect.env，至少要有：
#   AD_DATA=/数据盘/上的/项目目录      # 运行目录、日志、依赖（deps/dotnet）、权重都在这下面
# 可选：AD_PY（Python 解释器，默认 $AD_REPO/.venv/bin/python）、STS2_DOTNET（dotnet 可执行文件，默认 $AD_DATA/deps/dotnet/dotnet）。
# AD_REPO 为 game-v0.114.0 目录：sbatch 会把作业脚本复制到别处再运行，所以由 submit.sh 算好、随环境传进作业。
if [ -z "${AD_REPO:-}" ]; then
  AD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
fi
[ -f "$HOME/.config/alphadefect.env" ] && . "$HOME/.config/alphadefect.env"
: "${AD_DATA:?没有 AD_DATA：在 ~/.config/alphadefect.env 里写 AD_DATA=数据盘上的项目目录}"
export AD_REPO AD_DATA
export AD_PY=${AD_PY:-$AD_REPO/.venv/bin/python}
export STS2_DOTNET=${STS2_DOTNET:-$AD_DATA/deps/dotnet/dotnet}
export DOTNET_ROOT=$(dirname "$STS2_DOTNET")
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 DOTNET_CLI_UI_LANGUAGE=en
# 编译缓存放数据盘（torch.compile / Triton）
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$AD_DATA/cache/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$AD_DATA/cache/triton}
[ -x "$AD_PY" ] || { echo "没有 Python 环境 $AD_PY" >&2; return 1 2>/dev/null || exit 1; }
[ -x "$STS2_DOTNET" ] || { echo "没有 dotnet：$STS2_DOTNET" >&2; return 1 2>/dev/null || exit 1; }
[ -f "$AD_REPO/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll" ] || { echo "引擎还没编译（$AD_REPO/engine/Sts2Headless）" >&2; return 1 2>/dev/null || exit 1; }
