from refpacks.build import cpu_offload_budget_gib


def test_cpu_offload_budget_leaves_generation_headroom():
    assert cpu_offload_budget_gib(27) == 13
    assert cpu_offload_budget_gib(43) == 21
    assert cpu_offload_budget_gib(1) == 1
    assert cpu_offload_budget_gib(27, "8") == 8
    assert cpu_offload_budget_gib(27, "999") == 13
    assert cpu_offload_budget_gib(27, "nonsense") == 13
