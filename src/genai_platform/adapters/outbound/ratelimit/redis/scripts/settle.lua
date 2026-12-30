-- Settle a reservation with actual usage; refund the unused part to the TPM window.
-- KEYS[1] reservation hash   KEYS[2] tpm window key the reservation was charged to
-- ARGV[1] actual_tokens
-- Returns tokens refunded, or -1 if the reservation is not pending (already settled/refunded).
if redis.call('HGET', KEYS[1], 'state') ~= 'pending' then
  return -1
end
local tokens = tonumber(redis.call('HGET', KEYS[1], 'tokens'))
local actual = tonumber(ARGV[1])
redis.call('HSET', KEYS[1], 'state', 'settled')
if redis.call('EXISTS', KEYS[2]) == 0 then
  return 0  -- window already rolled off: capacity is back anyway
end
if actual > tokens then
  redis.call('INCRBY', KEYS[2], actual - tokens)  -- overrun: keep the window honest
  return 0
end
local give = math.min(tokens - actual, tonumber(redis.call('GET', KEYS[2])))
if give > 0 then
  redis.call('DECRBY', KEYS[2], give)
end
return give
