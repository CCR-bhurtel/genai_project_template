-- Acquire a lease and mint a fencing token atomically.
-- KEYS[1] lease hash   KEYS[2] fence counter (never expires; monotonic per resource)
-- ARGV[1] lease_id     ARGV[2] owner_id       ARGV[3] ttl_ms
-- Returns {1, fence} on success, {0, 0} if a live lease exists.
if redis.call('EXISTS', KEYS[1]) == 1 then
  return {0, 0}
end
local fence = redis.call('INCR', KEYS[2])
redis.call('HSET', KEYS[1], 'lease_id', ARGV[1], 'owner', ARGV[2], 'fence', fence)
redis.call('PEXPIRE', KEYS[1], ARGV[3])
return {1, fence}
