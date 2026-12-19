# Candidate settings for the three search methods in Table C.4.
PRIMARY = ("CE-APSO", "ALNS-1", "ALNS-2")


def grid(n):
    ce = [
        {},
        dict(particles=16, local_search_interval=3, elite_count=2, opportunity_weight=0.75,
             mutation_rate=0.06, stall_reinitialize=12),
        dict(particles=24, local_search_interval=5, elite_count=3, opportunity_weight=0.35,
             mutation_rate=0.035, stall_reinitialize=18),
        dict(particles=32, local_search_interval=4, elite_count=1, opportunity_weight=1.0,
             mutation_rate=0.08, stall_reinitialize=15, cognitive=1.65, social=1.65)]
    base = [
        {},
        dict(removal_low=0.05, removal_high=0.20, reaction=0.25, segment_length=30,
             cooling=0.998, start_temperature_ratio=0.01),
        dict(removal_low=0.15, removal_high=0.40, reaction=0.15, segment_length=80,
             cooling=0.999, start_temperature_ratio=0.02),
        dict(removal_low=0.08, removal_high=0.25, reaction=0.30, segment_length=40,
             cooling=0.995, start_temperature_ratio=0.008)]
    richer = [base[0]] + [dict(x, bulk_probability=p) for x, p in zip(base[1:], [0.2, 0.5, 0.3])]
    return {m: [dict(method=m, label=f"{m}_{i}", params=p) for i, p in enumerate(group[:n])]
            for m, group in zip(PRIMARY, [ce, base, richer])}
