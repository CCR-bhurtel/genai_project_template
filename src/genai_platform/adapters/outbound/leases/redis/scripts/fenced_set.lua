-- Storage-side fencing for state writes (checkpoints).
-- KEYS[1] data key   KEYS[2] high-water fence key
-- ARGV[1] fencing_token   ARGV[2] value   ARGV[3] ttl_ms (0 = no expiry)
-- Returns 1 if written, 0 if the token is older than one already applied (stale writer).
local high = tonumber(redis.call('GET', KEYS[2]) or '0')
local token = tonumber(ARGV[1])
if token < high then
  return 0
end
redis.call('SET', KEYS[2], token)
if tonumber(ARGV[3]) > 0 then
  redis.call('SET', KEYS[1], ARGV[2], 'PX', ARGV[3])
  redis.call('PEXPIRE', KEYS[2], ARGV[3])
else
  redis.call('SET', KEYS[1], ARGV[2])
end
return 1
