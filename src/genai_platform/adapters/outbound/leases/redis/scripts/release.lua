-- Compare-and-delete: never DEL blindly, or a slow worker could free a newer owner's lease.
-- KEYS[1] lease hash   ARGV[1] lease_id
if redis.call('HGET', KEYS[1], 'lease_id') == ARGV[1] then
  return redis.call('DEL', KEYS[1])
end
return 0
