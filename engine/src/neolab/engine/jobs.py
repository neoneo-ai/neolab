"""作业队列（M6-P1）：GPU 上串行执行，作业快照可查询/取消（v1 口径：串行队列）。

`runner(job)` 由 api 注入。取消在步间生效：采样循环里的 `cancel()` 命中 = `job_cancelled`，
GPU 不被两个作业同时占用（计划里的"GPU session 与串行队列"）。
"""
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field

from neolab.engine.families.base import EngineError


@dataclass
class Job:
    id: str
    request: dict
    status: str = "queued"          # queued / running / succeeded / failed / cancelled
    stage: str = "queued"           # queued / load / condition / denoise / decode / done
    step: int = 0
    steps: int = 0
    family: str = ""
    kind: str = "image"             # image / video / preload（同一串行队列，显存不打架）
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    artifacts: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    code: str | None = None
    error: str | None = None
    details: dict = field(default_factory=dict)   # EngineError.details 原样落进快照（机器读）

    def snapshot(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


class JobStore:
    def __init__(self, runner):
        self.runner = runner
        self.jobs = {}
        self.queue = queue.Queue()
        self.thread = None
        self.lock = threading.Lock()
        self.cancelled = set()

    def submit(self, req, kind="image"):
        """入队：`kind` = image / video / preload。作业快照带 kind，Neo-Studio 按它选轮询口径。

        `req` 只吃三个同形位：`to_dict()`（进快照）、`steps`（预装载请求恒 0）、`family`。
        """
        job = Job(id=uuid.uuid4().hex[:8], request=req.to_dict(), steps=req.steps,
                  family=req.family, kind=kind)
        with self.lock:
            self.jobs[job.id] = job
        self.queue.put(job.id)
        self._ensure_worker()
        return job

    def _ensure_worker(self):
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._loop, daemon=True)
                self.thread.start()

    def _loop(self):
        while True:
            try:
                jid = self.queue.get(timeout=0.25)
            except queue.Empty:
                return  # 队列排空就退出线程，下次 submit 重启，避免常驻空转
            job = self.jobs[jid]
            if jid in self.cancelled:
                job.status, job.stage, job.code = "cancelled", "cancelled", "job_cancelled"
                job.error, job.finished = "排队中被取消", time.time()
                continue
            job.status, job.started = "running", time.time()
            try:
                res = self.runner(job)
                job.status, job.stage = "succeeded", "done"
                job.artifacts, job.metrics = res.get("artifacts", []), res.get("metrics", {})
                job.finished = time.time()
            except EngineError as e:
                job.status = "cancelled" if e.code == "job_cancelled" else "failed"
                job.code, job.error, job.finished = e.code, e.message, time.time()
                job.details = dict(getattr(e, "details", None) or {})
            except Exception as e:
                job.status, job.code, job.error = "failed", "internal", f"{type(e).__name__}: {e}"
                job.finished = time.time()

    def progress(self, job, stage, step, total):
        job.stage, job.step = stage, step

    def is_cancelled(self, job_id):
        return job_id in self.cancelled

    def cancel(self, job_id):
        job = self.get(job_id)
        self.cancelled.add(job_id)
        if job.status == "queued":
            job.status, job.stage = "cancelled", "cancelled"
        return job.snapshot()

    def get(self, job_id):
        if job_id not in self.jobs:
            raise EngineError("job_not_found", f"作业 {job_id!r} 不存在")
        return self.jobs[job_id]

    def list_jobs(self):
        return [j.snapshot() for j in sorted(self.jobs.values(), key=lambda j: j.created)]
