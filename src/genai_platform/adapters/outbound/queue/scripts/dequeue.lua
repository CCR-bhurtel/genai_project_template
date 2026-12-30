-- Claim the oldest visible job and hide it for the visibility timeout.
-- KEYS[1] visibility zset (score = visible_at_ms)   KEYS[2] jobs hash
-- ARGV[1] now_ms   ARGV[2] visibility_timeout_ms
local ids = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, 1)
if #ids == 0 then
  return false
end
redis.call('ZADD', KEYS[1], tonumber(ARGV[1]) + tonumber(ARGV[2]), ids[1])
return redis.call('HGET', KEYS[2], ids[1])
