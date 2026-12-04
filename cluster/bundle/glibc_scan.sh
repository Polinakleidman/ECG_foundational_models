#!/bin/bash
# Highest GLIBC / GLIBCXX symbol version required by the shared objects of each bundled environment.
cd /tmp/pk_bundle/stage/ecg-fm-ood/envs
for e in py312 main fm; do
  find $e -type f \( -name "*.so" -o -name "*.so.*" \) -print0 | xargs -0 -P 8 -n 40 sh -c '
    for f in "$@"; do
      v=$(objdump -T "$f" 2>/dev/null | grep -o "GLIBC_[0-9.]*" | sort -uV | tail -1)
      [ -n "$v" ] && echo "$v $f"
    done' sh > /tmp/pk_bundle/glibc_$e.txt
  echo "== $e: $(wc -l < /tmp/pk_bundle/glibc_$e.txt) objects; highest versions:"
  cut -d" " -f1 /tmp/pk_bundle/glibc_$e.txt | sort -V | uniq -c | tail -6
  echo "   objects needing more than GLIBC_2.28:"
  awk '{split($1,a,"_"); split(a[2],b,"."); if (b[1]>2 || (b[1]==2 && b[2]>28)) print "   " $0}' /tmp/pk_bundle/glibc_$e.txt | head -15
done
echo "node glibc: $(ldd --version | head -1)"; cat /etc/os-release | head -2
echo GLIBC_SCAN_DONE
