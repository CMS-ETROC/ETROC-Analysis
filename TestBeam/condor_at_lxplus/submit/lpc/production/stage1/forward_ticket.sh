src=$(klist 2>/dev/null | sed -n 's/^Ticket cache: FILE://p')
[ -n "$src" ] || { echo "$(hostname -s): no forwarded ticket cache"; exit 1; }
case "$(hostname -s)" in cmslpc319) names="stage1 redecode" ;; cmslpc363) names="mac2 mac3 mac4" ;; *) echo "wrong node"; exit 1 ;; esac
for n in $names; do
  t=/tmp/krb5cc_58548_$n
  [ "$src" = "$t" ] && continue
  cp "$src" $t.new && chmod 600 $t.new && mv -f $t.new $t
  echo "$(hostname -s) $n: $(klist -c $t 2>/dev/null | awk '/krbtgt/{print "valid " $1, $2, "to", $3, $4}')"
done
