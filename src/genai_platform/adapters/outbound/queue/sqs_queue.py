"""AWS SQS queue (``aioboto3``, imported lazily). Visibility timeout maps natively; ``ack`` needs
the receipt handle, which is tracked per dequeued job id in-process."""

from __future__ import annotations

from genai_platform.domain.ports.queue import Job


class SQSQueue:
    def __init__(self, *, queue_url: str, region: str = "us-east-1") -> None:
        import aioboto3

        # TODO(live-adapter): requires AWS credentials and an existing SQS queue (FIFO for dedupe).
        self._session = aioboto3.Session()
        self._url = queue_url
        self._region = region
        self._receipts: dict[str, str] = {}

    async def enqueue(self, job: Job) -> bool:
        async with self._session.client("sqs", region_name=self._region) as sqs:
            kwargs = {"QueueUrl": self._url, "MessageBody": job.model_dump_json()}
            if self._url.endswith(".fifo"):
                kwargs |= {"MessageGroupId": job.tenant_id, "MessageDeduplicationId": job.idempotency_key or job.job_id}
            await sqs.send_message(**kwargs)
        return True

    async def dequeue(self, *, visibility_timeout_seconds: float) -> Job | None:
        async with self._session.client("sqs", region_name=self._region) as sqs:
            resp = await sqs.receive_message(
                QueueUrl=self._url,
                MaxNumberOfMessages=1,
                WaitTimeSeconds=1,
                VisibilityTimeout=int(visibility_timeout_seconds),
            )
        msgs = resp.get("Messages") or []
        if not msgs:
            return None
        job = Job.model_validate_json(msgs[0]["Body"])
        self._receipts[job.job_id] = msgs[0]["ReceiptHandle"]
        return job

    async def ack(self, job_id: str) -> None:
        handle = self._receipts.pop(job_id, None)
        if handle:
            async with self._session.client("sqs", region_name=self._region) as sqs:
                await sqs.delete_message(QueueUrl=self._url, ReceiptHandle=handle)

    async def nack(self, job: Job, *, delay_seconds: float = 0.0) -> None:
        await self.ack(job.job_id)
        async with self._session.client("sqs", region_name=self._region) as sqs:
            await sqs.send_message(
                QueueUrl=self._url,
                DelaySeconds=min(900, int(delay_seconds)),
                MessageBody=job.model_copy(update={"attempts": job.attempts + 1}).model_dump_json(),
            )
