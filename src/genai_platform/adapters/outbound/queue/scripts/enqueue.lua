-- Commit the job and its optional deduplication key in one server round trip.
-- All keys share a Redis Cluster hash tag. Set the dedupe key last.
if ARGV[4] ~= '' and redis.call('EXISTS', KEYS[3]) == 1 then
  return 0
end
redis.call('HSET', KEYS[1], ARGV[1], ARGV[2])
redis.call('ZADD', KEYS[2], ARGV[3], ARGV[1])
if ARGV[4] ~= '' then
  redis.call('SET', KEYS[3], ARGV[1], 'EX', ARGV[4])
end
return 1
