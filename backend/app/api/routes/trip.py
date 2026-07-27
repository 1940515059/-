from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

import json

from app.models.schemas import (
    Itinerary,
    TokenStatsResponse,
    TripDetailResponse,
    TripEditRequest,
    TripListResponse,
    TripRequest,
    TripSaveRequest,
)
from app.services.city_registry_service import CityCoverageTier
from app.services.city_resolver_service import (
    CityResolutionUnavailableError,
    resolve_city,
)
from app.services.place_candidate_service import (
    CandidateCollectionUnavailableError,
    PlaceCandidateCategory,
    collect_city_candidate_pool,
)
from app.services.storage_service import (
    delete_itinerary_by_trip_id,
    get_itinerary_by_trip_id,
    get_token_stats,
    list_saved_itineraries,
    save_itinerary,
)
from app.services.trip_service import (
    edit_trip_itinerary,
    generate_dynamic_trip_itinerary,
    generate_trip_itinerary,
)


router = APIRouter(prefix="/trip", tags=["trip"])


@router.get("", response_model=TripListResponse)
def list_trips() -> TripListResponse:
    """返回已保存行程的摘要列表。"""
    return list_saved_itineraries()


@router.post("/generate", response_model=Itinerary)
def generate_trip(request: TripRequest) -> Itinerary:
    """生成结构化 itinerary。"""
    try:
        city_resolution = resolve_city(request.destination)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "invalid_destination",
                "message": str(exc),
            },
        ) from exc
    except CityResolutionUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "city_resolution_unavailable",
                "message": str(exc),
                "reason": exc.reason,
            },
        ) from exc

    if city_resolution.tier is CityCoverageTier.INSUFFICIENT_DATA:
        is_province_scope = (
            city_resolution.resolution_reason == "province_requires_city"
        )
        province_example = (
            "，例如输入“西宁”"
            if "青海" in city_resolution.city
            else ""
        )
        raise HTTPException(
            status_code=422,
            detail={
                "code": (
                    "unsupported_destination_scope"
                    if is_province_scope
                    else "insufficient_city_data"
                ),
                "message": (
                    (
                        f"“{city_resolution.city}”是省级目的地，当前版本支持单城市规划。"
                        f"请输入省内具体城市{province_example}后重试。"
                    )
                    if is_province_scope
                    else (
                        f"暂时无法确认“{city_resolution.city}”是可规划的旅游目的地，"
                        "请检查城市名称后重试。"
                    )
                ),
                "destination": city_resolution.city,
                "coverage_tier": city_resolution.tier.value,
                "administrative_level": city_resolution.administrative_level,
            },
        )

    if city_resolution.tier is CityCoverageTier.DYNAMIC:
        try:
            candidate_pool = collect_city_candidate_pool(
                city=city_resolution.city,
                adcode=city_resolution.adcode,
                administrative_level=city_resolution.administrative_level,
            )
        except CandidateCollectionUnavailableError as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "candidate_collection_unavailable",
                    "message": str(exc),
                    "destination": city_resolution.city,
                    "reason": exc.reason,
                    "category": exc.category,
                },
            ) from exc

        candidate_counts = {
            category.value: len(candidate_pool.candidates_for(category))
            for category in PlaceCandidateCategory
        }
        minimum_counts = {
            category.value: minimum
            for category, minimum in candidate_pool.minimum_counts.items()
        }
        if not candidate_pool.meets_minimum:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "insufficient_candidate_data",
                    "message": (
                        f"“{city_resolution.city}”的可验证地点候选不足，"
                        "暂时无法生成可靠行程。"
                    ),
                    "destination": city_resolution.city,
                    "coverage_tier": city_resolution.tier.value,
                    "candidate_counts": candidate_counts,
                    "minimum_counts": minimum_counts,
                    "shortages": {
                        category.value: shortage
                        for category, shortage in candidate_pool.shortages.items()
                    },
                },
            )

        normalized_request = request.model_copy(
            update={"destination": city_resolution.city},
        )
        return generate_dynamic_trip_itinerary(
            normalized_request,
            candidate_pool,
        )

    normalized_request = request.model_copy(
        update={"destination": city_resolution.city},
    )
    return generate_trip_itinerary(normalized_request)


def _sse_event(event: str, data: dict | str) -> str:
    """构建 SSE 格式的事件。"""
    payload = json.dumps(data, ensure_ascii=False) if isinstance(data, dict) else data
    return f"event: {event}\ndata: {payload}\n\n"


@router.post("/generate-stream")
def generate_trip_stream(request: TripRequest):
    """流式生成行程，通过 SSE 推送大纲、逐天详情和最终结果。"""
    try:
        city_resolution = resolve_city(request.destination)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={
            "code": "invalid_destination", "message": str(exc),
        }) from exc
    except CityResolutionUnavailableError as exc:
        raise HTTPException(status_code=503, detail={
            "code": "city_resolution_unavailable", "message": str(exc), "reason": exc.reason,
        }) from exc

    if city_resolution.tier is CityCoverageTier.INSUFFICIENT_DATA:
        is_province = city_resolution.resolution_reason == "province_requires_city"
        raise HTTPException(status_code=422, detail={
            "code": "unsupported_destination_scope" if is_province else "insufficient_city_data",
            "message": (
                f"\"{city_resolution.city}\"是省级目的地，请输入省内具体城市后重试。"
                if is_province
                else f"暂时无法确认\"{city_resolution.city}\"是可规划的旅游目的地。"
            ),
        })

    def event_stream():
        _stream_total = __import__("time").time()
        yield _sse_event("progress", {"stage": "start", "detail": "开始处理..."})
        yield _sse_event("progress", {"stage": "city", "detail": f"目的地：{city_resolution.city}"})

        if city_resolution.tier is CityCoverageTier.DYNAMIC:
            # 动态城市：暂保持原样
            try:
                candidate_pool = collect_city_candidate_pool(
                    city=city_resolution.city,
                    adcode=city_resolution.adcode,
                    administrative_level=city_resolution.administrative_level,
                )
            except CandidateCollectionUnavailableError as exc:
                yield _sse_event("error", {"message": str(exc), "code": "candidate_collection_unavailable"})
                return

            if not candidate_pool.meets_minimum:
                yield _sse_event("error", {"message": f"\"{city_resolution.city}\"地点候选不足", "code": "insufficient_candidate_data"})
                return

            yield _sse_event("progress", {"stage": "generate", "detail": "正在生成行程..."})
            normalized_request = request.model_copy(update={"destination": city_resolution.city})
            itinerary = generate_dynamic_trip_itinerary(normalized_request, candidate_pool)
            yield _sse_event("result", itinerary.model_dump(mode="json"))
            return

        # ===== 策划城市：拆分步骤实时推送 =====
        from app.agents.trip_planner_agent import (
            collect_trip_context,
            generate_planner_draft_parallel,
        )
        normalized_request = request.model_copy(update={"destination": city_resolution.city})
        day_count = max((request.end_date - request.start_date).days + 1, 1)

        # Step 1: RAG 检索
        yield _sse_event("progress", {"stage": "rag", "detail": "正在检索本地攻略..."})
        rag_contexts, rewrite_usage, rerank_usage, embedding_usage = collect_trip_context(
            destination=normalized_request.destination,
            preferences=normalized_request.preferences,
            pace=normalized_request.pace,
            special_notes=normalized_request.special_notes,
        )

        # Step 2: 大纲 + 并行展开
        yield _sse_event("progress", {"stage": "outline", "detail": "正在生成行程大纲..."})

        draft, planner_usage = generate_planner_draft_parallel(
            normalized_request, rag_contexts, day_count
        )
        if draft is None:
            yield _sse_event("error", {"message": "行程生成失败，请重试", "code": "generation_failed"})
            return

        # 推送 summary（前端收到后立刻切换结果页并显示概览）
        yield _sse_event("summary", {
            "summary": draft.summary,
            "destination": normalized_request.destination,
            "day_count": day_count,
            "tips": draft.tips,
        })

        # 逐天推送（前端收到一个显示一个）
        for day in draft.days:
            yield _sse_event("day", day.model_dump(mode="json"))

        # Step 3: 从 draft 构建 itinerary（不再重复 RAG 和 LLM）
        yield _sse_event("progress", {"stage": "generate", "detail": "正在补充地图和天气信息..."})

        from datetime import timedelta as _td
        from app.models.schemas import (
            BudgetBreakdown, DayPlan, HotelItem, Itinerary, MealItem,
            SpotItem, TokenUsage, TransportItem,
        )
        from app.services.trip_service import _refresh_budget_breakdown, _maybe_enrich_itinerary_with_map_data
        from app.services.fallback_candidates import extract_fallback_candidates

        fallback = extract_fallback_candidates(rag_contexts)
        fallback_hotel = fallback["hotels"][0] if fallback["hotels"] else None

        from app.services.trip_service import _estimate_ticket_cost, _build_hotel_weights, _build_meal_weights, _build_transport_weights, _prorate_amounts

        _day_count = len(draft.days)
        _ticket_costs = [_estimate_ticket_cost(d.spot_name, d.spot_description) for d in draft.days]
        _ticket_total = round(sum(_ticket_costs), 2)
        _target = normalized_request.budget * (0.78 if normalized_request.pace == "轻松" else 0.92 if normalized_request.pace == "紧凑" else 0.85)
        _other_budget = round(normalized_request.budget * (0.05 + min(_day_count, 4) * 0.01), 2)
        _allocatable = max(_target - _ticket_total - _other_budget, normalized_request.budget * 0.45)

        _hotel_level = normalized_request.hotel_level or "舒适型"
        if "豪华" in _hotel_level: _hotel_ratio = 0.62
        elif "高档" in _hotel_level or "高端" in _hotel_level: _hotel_ratio = 0.56
        elif "经济" in _hotel_level: _hotel_ratio = 0.40
        else: _hotel_ratio = 0.50
        _meal_ratio = 0.28 if "美食" in normalized_request.preferences else 0.22
        _transport_ratio = max(0.12, 1 - _hotel_ratio - _meal_ratio)
        _ratio_sum = _hotel_ratio + _meal_ratio + _transport_ratio

        _daily_hotel = _prorate_amounts(_allocatable * _hotel_ratio / _ratio_sum, _build_hotel_weights(_day_count, normalized_request.start_date))
        _daily_meal = _prorate_amounts(_allocatable * _meal_ratio / _ratio_sum, _build_meal_weights(_day_count, normalized_request.preferences))
        _daily_transport = _prorate_amounts(_allocatable * _transport_ratio / _ratio_sum, _build_transport_weights(_day_count, normalized_request.pace))

        _days: list[DayPlan] = []
        for _idx, _day in enumerate(draft.days):
            _date = normalized_request.start_date + _td(days=_day.day_index - 1)
            _days.append(DayPlan(
                day_index=_day.day_index,
                date=_date,
                theme=_day.theme,
                spots=[SpotItem(name=_day.spot_name, description=_day.spot_description, location=normalized_request.destination, estimated_cost=_ticket_costs[_idx])],
                meals=[MealItem(name=_day.meal_name, meal_type="午餐", notes=_day.meal_notes, estimated_cost=_daily_meal[_idx])],
                hotel=HotelItem(name=fallback_hotel, level=_hotel_level, location=normalized_request.destination, estimated_cost=_daily_hotel[_idx]) if fallback_hotel else None,
                transport=[TransportItem(mode="打车", from_place=f"{normalized_request.destination} 出发点", to_place=_day.spot_name, estimated_cost=_daily_transport[_idx], duration="30 分钟")],
                notes=[f"当前旅行节奏：{normalized_request.pace or '适中'}", _day.daily_note],
            ))

        itinerary = Itinerary(
            trip_id=f"trip_{normalized_request.destination}_{normalized_request.start_date.isoformat()}",
            destination=normalized_request.destination,
            summary=draft.summary,
            days=_days,
            estimated_budget=0.0,
            budget_breakdown=BudgetBreakdown(),
            tips=draft.tips,
            source_notes=["Itinerary assembled by streaming endpoint with parallel planner draft."],
            token_usage=TokenUsage(
                rewrite_prompt_tokens=rewrite_usage.get("prompt_tokens", 0),
                rewrite_completion_tokens=rewrite_usage.get("completion_tokens", 0),
                embedding_prompt_tokens=embedding_usage.get("prompt_tokens", 0),
                embedding_completion_tokens=embedding_usage.get("completion_tokens", 0),
                planner_prompt_tokens=planner_usage.get("prompt_tokens", 0),
                planner_completion_tokens=planner_usage.get("completion_tokens", 0),
                rerank_prompt_tokens=rerank_usage.get("prompt_tokens", 0),
                rerank_completion_tokens=rerank_usage.get("completion_tokens", 0),
            ),
        )
        _t_map = __import__("time").time()
        itinerary = _refresh_budget_breakdown(itinerary, normalized_request.budget)
        itinerary = _maybe_enrich_itinerary_with_map_data(itinerary, city=normalized_request.destination, request_budget=normalized_request.budget)
        print(f"[timing] 地图+天气+预算: {__import__('time').time() - _t_map:.1f}s")
        print(f"[timing] ====== 总耗时(流式): {__import__('time').time() - _stream_total:.1f}s ======")
        yield _sse_event("progress", {"stage": "done", "detail": "行程生成完成！"})
        yield _sse_event("result", itinerary.model_dump(mode="json"))

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/stats", response_model=TokenStatsResponse)
def get_trip_token_stats() -> TokenStatsResponse:
    """返回所有已保存行程的 token 消耗统计。"""
    return get_token_stats()


@router.post("/edit", response_model=Itinerary)
def edit_trip(request: TripEditRequest) -> Itinerary:
    """根据用户编辑指令返回更新后的 itinerary。"""
    return edit_trip_itinerary(request)


@router.post("/save")
def save_trip(request: TripSaveRequest) -> dict[str, str]:
    """保存 itinerary，并返回 trip_id。"""
    saved_trip_id = save_itinerary(request.itinerary)
    return {
        "message": "Trip itinerary saved successfully.",
        "trip_id": saved_trip_id,
    }


@router.get("/{trip_id}", response_model=TripDetailResponse)
def get_trip_detail(trip_id: str) -> TripDetailResponse:
    """根据 trip_id 查询已保存 itinerary。"""
    trip_detail = get_itinerary_by_trip_id(trip_id)
    if trip_detail is None:
        raise HTTPException(status_code=404, detail="Trip not found.")
    return trip_detail


@router.delete("/{trip_id}")
def delete_trip(trip_id: str) -> dict[str, str]:
    """根据 trip_id 删除已保存 itinerary。"""
    deleted = delete_itinerary_by_trip_id(trip_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Trip not found.")
    return {
        "message": "Trip itinerary deleted successfully.",
        "trip_id": trip_id,
    }
