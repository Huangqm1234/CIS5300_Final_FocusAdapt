SEPARATOR = "\n\n"
BOUNDARY_MARGIN = 2


def count_tokens(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))


def fixed_suffix(headings):
    return "".join(SEPARATOR + heading for heading in headings)


def body_allowance(tokenizer, budget, target, prefix, heading, future_headings, context):
    
    separator = SEPARATOR if prefix else ""
    fixed = separator + heading
    future = fixed_suffix(future_headings)
    overhead = count_tokens(tokenizer, fixed)
    skeleton_tokens = count_tokens(tokenizer, prefix + fixed + future)
    future_reserve = (BOUNDARY_MARGIN + 1) * len(future_headings)
    nominal = target - overhead - BOUNDARY_MARGIN
    available = budget - skeleton_tokens - future_reserve - BOUNDARY_MARGIN
    cap = min(nominal, available)
    if cap < 1:
        raise ValueError(f"{context}: cannot fit heading/separator, margin and a body token; "
                         f"budget={budget}, target={target}, fixed={overhead}, "
                         f"skeleton={skeleton_tokens}, future_reserve={future_reserve}, cap={cap}")
    return {
        "separator": separator, "separator_tokens": count_tokens(tokenizer, separator),
        "fixed_overhead_tokens": overhead, "boundary_margin_tokens": BOUNDARY_MARGIN,
        "prefix_tokens": count_tokens(tokenizer, prefix),
        "future_fixed_tokens": count_tokens(tokenizer, future),
        "fixed_completion_tokens": skeleton_tokens, "future_body_reserve_tokens": future_reserve,
        "nominal_body_allowance": nominal, "remaining_body_allowance": available,
        "body_target_tokens": cap, "generation_cap": cap, "safety_cap": cap,
    }


def check_completion(tokenizer, text, budget, future_headings, context):
    
    actual = count_tokens(tokenizer, text)
    with_future = count_tokens(tokenizer, text + fixed_suffix(future_headings))
    reserve = (BOUNDARY_MARGIN + 1) * len(future_headings)
    if actual > budget or with_future + reserve > budget:
        raise ValueError(f"{context}: strict budget exceeded; actual={actual}, budget={budget}, "
                         f"with_future_headings={with_future}, future_body_reserve={reserve}; "
                         "output was not shortened or checkpointed")
    return actual


def equal_allocations(budget, count):
    if type(budget) is not int or budget <= 0 or type(count) is not int or count <= 0:
        raise ValueError("budget and topic count must be positive integers")
    quotient, remainder = divmod(budget, count)
    return [quotient + (index < remainder) for index in range(count)]
