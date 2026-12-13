#!/bin/sh
# 把 support/cudnn-include 里的每个头软链进 build/toolkit/include。
#
# 为什么需要：官方 cuDNN 9 的头是分层结构（cudnn.h 只是聚合头，正文在
# cudnn_ops.h / cudnn_cnn.h / cudnn_adv.h / cudnn_graph.h 里）。cudnn.h 用
# 引号相对路径 include 同级子头，编译器按「包含它的文件所在目录」搜索，
# 也就是 build/toolkit/include，而不是软链目标目录。所以子头必须在
# toolkit/include 里各有一份软链，否则 cudnn_frontend 一上来就报
# 'cudnn_ops.h' file not found。
#
# 幂等：已存在的条目跳过，不覆盖手工放置的文件。
set -eu

PT="$(cd "$(dirname "$0")" && pwd)"
SRC="$PT/support/cudnn-include"
DST="$PT/build/toolkit/include"

test -d "$SRC" || { echo "missing $SRC" >&2; exit 1; }
test -d "$DST" || { echo "missing $DST (run 10-toolkit assembly first)" >&2; exit 1; }

for f in "$SRC"/*.h; do
    name=$(basename "$f")
    if [ -e "$DST/$name" ] || [ -L "$DST/$name" ]; then
        continue
    fi
    ln -s "$f" "$DST/$name"
    echo "linked $name"
done
