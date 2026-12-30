-- Atomic dual RPM + TPM reservation using a sliding-window counter.
-- estimate = floor(prev_window * prev_weight) + current_window
-- Nothing is incremented unless BOTH limits admit the request.
--
-- KEYS[1] rpm current window   KEYS[2] rpm previous window
-- KEYS[3] tpm current window   KEYS[4] tpm previous window
-- KEYS[5] reservation hash
-- ARGV[1] rpm_limit  ARGV[2] tpm_limit  ARGV[3] tokens  ARGV[4] prev_weight (0..1)
-- ARGV[5] window key ttl ms    ARGV[6] reservation ttl ms   ARGV[7] retry_after_ms
-- Returns {allowed(0|1), reason, retry_after_ms, remaining_rpm, remaining_tpm}
local rpm_limit = tonumber(ARGV[1])
local tpm_limit = tonumber(ARGV[2])
local tokens = tonumber(ARGV[3])
local w = tonumber(ARGV[4])

if tokens > tpm_limit then
  return {0, 'tpm_request_too_large', 0, 0, 0}
end

local rpm_est = math.floor(tonumber(redis.call('GET', KEYS[2]) or '0') * w) + tonumber(redis.call('GET', KEYS[1]) or '0')
local tpm_est = math.floor(tonumber(redis.call('GET', KEYS[4]) or '0') * w) + tonumber(redis.call('GET', KEYS[3]) or '0')

if rpm_est + 1 > rpm_limit then
  return {0, 'rpm', tonumber(ARGV[7]), 0, math.max(0, tpm_limit - tpm_est)}
end
if tpm_est + tokens > tpm_limit then
  return {0, 'tpm', tonumber(ARGV[7]), math.max(0, rpm_limit - rpm_est), math.max(0, tpm_limit - tpm_est)}
end

redis.call('INCR', KEYS[1])
redis.call('PEXPIRE', KEYS[1], ARGV[5])
redis.call('INCRBY', KEYS[3], tokens)
redis.call('PEXPIRE', KEYS[3], ARGV[5])
redis.call('HSET', KEYS[5], 'tokens', tokens, 'state', 'pending')
redis.call('PEXPIRE', KEYS[5], ARGV[6])
return {1, 'ok', 0, rpm_limit - rpm_est - 1, tpm_limit - tpm_est - tokens}
