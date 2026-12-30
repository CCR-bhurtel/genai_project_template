-- Refund a whole pending reservation (orphaned slot recovery). Idempotent.
-- KEYS[1] reservation hash   KEYS[2] tpm window key
-- Returns tokens refunded (0 if not pending).
if redis.call('HGET', KEYS[1], 'state') ~= 'pending' then
  return 0
end
redis.call('HSET', KEYS[1], 'state', 'refunded')
if redis.call('EXISTS', KEYS[2]) == 0 then
  return 0
end
local tokens = tonumber(redis.call('HGET', KEYS[1], 'tokens'))
local give = math.min(tokens, tonumber(redis.call('GET', KEYS[2])))
if give > 0 then
  redis.call('DECRBY', KEYS[2], give)
end
return give
