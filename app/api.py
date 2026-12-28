"""Local, bounded HTTP interface for CampusRAG."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import logging
from time import monotonic
from typing import Literal

from fastapi import FastAPI, HTTPException
import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.chains.evidence import split_questions
from app.service import inference_deadline, load_service

log = logging.getLogger(__name__)


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=500)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):
        if len(split_questions(value)) > 5:
            raise ValueError("一次最多提交 5 个子问题")
        return value


class Source(BaseModel):
    number: int
    chunk_id: str
    title: str
    url: str
    sections: list[str]
    text: str


class SearchResult(BaseModel):
    hits: list[Source]


class Answer(BaseModel):
    action: Literal["answer", "partial", "clarify", "insufficient"]
    answer: str
    citations: list[Source]
    missing: list[str]


class InspectQuery(Query):
    strategy: Literal["dense", "hybrid"] = "hybrid"


class Stage(BaseModel):
    name: str
    ms: float
    ids: list[str]


class Inspection(Answer):
    strategy: Literal["dense", "hybrid"]
    backend: Literal["milvus", "snapshot"]
    stages: list[Stage]
    hits: list[Source]
    qa_ms: float
    total_ms: float


class Health(BaseModel):
    status: Literal["ok"]
    busy: bool


def source(hits, number):
    if type(number) is not int or not 1 <= number <= len(hits):
        raise ValueError("无效引用")
    hit = hits[number - 1]
    row = hit["entity"]
    ref = row["citation"]
    return Source(number=number, chunk_id=hit["id"], text=row["text"],
                  title=ref["title"], url=ref["url"], sections=ref["sections"])


def search(service, question):
    hits = service.retrieve(question)
    return SearchResult(hits=[source(hits, i) for i in range(1, len(hits) + 1)])


def answer(service, question):
    return format_answer(service.ask(question))


def format_answer(result):
    return Answer(action=result["action"], answer=result["answer"],
                  missing=result.get("missing", []),
                  citations=[source(result["hits"], i) for i in result["citations"]])


def inspect_answer(service, query):
    trace = service.inspect_answer(query.question, query.strategy)
    result = trace.pop("result")
    hits = result["hits"]
    return Inspection(**format_answer(result).model_dump(), **trace,
                      hits=[source(hits, i) for i in range(1, len(hits) + 1)])


ERRORS = {502: {"description": "推理失败或上游响应无效"},
          503: {"description": "等待队列已满或生成服务不可用"},
          504: {"description": "推理超时"}}


def create_app(factory=load_service, *, timeout=60, workers=2, queue_size=2):
    if type(workers) is not int or workers < 1 or type(queue_size) is not int or queue_size < 0:
        raise ValueError("执行位须为正整数，等待位须为非负整数")

    @asynccontextmanager
    async def lifespan(app):
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="campus") as worker:
            service = await loop.run_in_executor(worker, factory)
            slots = asyncio.BoundedSemaphore(workers)
            jobs = set()
            app.state.admitted = 0

            def finished(future):
                jobs.discard(future)
                slots.release()
                app.state.admitted -= 1
                if not future.cancelled():
                    future.exception()  # Consume late errors after an HTTP timeout.

            def execute(operation, question, deadline):
                token = inference_deadline.set(deadline)
                try:
                    if monotonic() >= deadline:
                        raise TimeoutError
                    return operation(service, question)
                finally:
                    inference_deadline.reset(token)

            async def infer(operation, question):
                # Admission is atomic on this event loop. Never enqueue in the
                # executor until a worker is available.
                if app.state.admitted >= workers + queue_size:
                    raise HTTPException(503, "等待队列已满，请稍后重试")
                app.state.admitted += 1
                deadline = monotonic() + timeout
                acquired = False
                job = None
                try:
                    async with asyncio.timeout(timeout):
                        await slots.acquire()
                        acquired = True
                        job = loop.run_in_executor(worker, execute, operation, question, deadline)
                        jobs.add(job)
                        job.add_done_callback(finished)
                        return await asyncio.shield(job)
                except (TimeoutError, httpx.TimeoutException) as exc:
                    raise HTTPException(504, "推理超时") from exc
                except httpx.ConnectError as exc:
                    raise HTTPException(503, "生成服务不可用") from exc
                except Exception as exc:
                    log.exception("CampusRAG inference failed")
                    raise HTTPException(502, "推理失败或上游响应无效") from exc
                finally:
                    # Once dispatched, only actual completion releases capacity.
                    if job is None:
                        if acquired:
                            slots.release()
                        app.state.admitted -= 1

            app.state.infer = infer
            try:
                yield
            finally:
                await asyncio.gather(*jobs, return_exceptions=True)
                await loop.run_in_executor(worker, service.close)
                del app.state.infer

    app = FastAPI(title="CampusRAG", lifespan=lifespan)

    @app.get("/health")
    async def health() -> Health:
        return Health(status="ok", busy=app.state.admitted > 0)

    @app.post("/retrieve", responses=ERRORS)
    async def retrieve(query: Query) -> SearchResult:
        return await app.state.infer(search, query.question)

    @app.post("/ask", responses=ERRORS)
    async def ask(query: Query) -> Answer:
        return await app.state.infer(answer, query.question)

    @app.post("/inspect", responses=ERRORS)
    async def inspect(query: InspectQuery) -> Inspection:
        return await app.state.infer(inspect_answer, query)

    return app


app = create_app()
