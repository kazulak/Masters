#!/bin/sh
# Three GETs against etag_server.py: a full one, a 304, and a full one after a change.
cd "$(dirname "$0")" && . ../testlib.sh
dir=$(mktemp -d)
defer "rm -r $dir"
echo "version 1" >$dir/resource
python3 etag_server.py 15110 $dir/resource >$dir/server.out 2>$dir/server.log &
defer "kill $!"
wait_for $dir/server.out serving
get() { ./http_cache_get http://127.0.0.1:15110/ $dir/cache 2>$dir/status; }

expect "the first GET returns the body" "version 1" "$(get)"
contains "the first GET is a full 200 response" $dir/status '^200 OK: stored \(ETag "[0-9a-f]{16}"\)'
expect "the second GET returns the same body" "version 1" "$(get)"
contains "the second GET is answered with 304" $dir/status '^304 Not Modified'
contains "the server sent 304 with no body" $dir/server.log '"GET / HTTP/1.1" 304'

echo "version 2" >$dir/resource
expect "after a change the new body arrives" "version 2" "$(get)"
contains "after a change the response is a full 200" $dir/status '^200 OK'
finish
