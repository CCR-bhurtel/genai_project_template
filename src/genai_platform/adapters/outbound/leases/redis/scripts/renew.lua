-- Compare-and-renew: only the current holder (same lease_id) may extend the TTL.
-- KEYS[1] lease hash   ARGV[1] lease_id   ARGV[2] ttl_ms
-- Returns 1 if renewed, 0 if the lease expired or belongs to someone else.
if redis.call('HGET', KEYS[1], 'lease_id') == ARGV[1] then
  redis.call('PEXPIRE', KEYS[1], ARGV[2])
  return 1
end
return 0
