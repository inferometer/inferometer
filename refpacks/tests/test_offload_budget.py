from refpacks.build import batch_size_for, cpu_offload_budget_gib


def test_batch_size_trades_memory_for_time():
    assert batch_size_for(24, None) == 24
    assert batch_size_for(24, "4") == 4
    assert batch_size_for(24, "999") == 24
    assert batch_size_for(24, "0") == 1
    assert batch_size_for(24, "nonsense") == 24
    assert batch_size_for(0, "4") == 1


def test_cpu_offload_budget_leaves_generation_headroom():
    assert cpu_offload_budget_gib(27) == 13
    assert cpu_offload_budget_gib(43) == 21
    assert cpu_offload_budget_gib(1) == 1
    assert cpu_offload_budget_gib(27, "8") == 8
    assert cpu_offload_budget_gib(27, "999") == 13
    assert cpu_offload_budget_gib(27, "nonsense") == 13
