"""配对令牌与网卡排序单测。"""
import time

import pytest

from neostudio import pairing


def test_issue_returns_single_use_token_with_ttl():
    store = pairing.PairingStore(ttl=300)
    issued = store.issue()
    assert len(issued["pair_token"]) == 32
    assert issued["single_use"] is True
    assert issued["expires_in"] == 300
    assert issued["expires_at"] > time.time()


def test_redeem_once_then_used():
    store = pairing.PairingStore(ttl=300)
    token = store.issue()["pair_token"]
    assert store.redeem(token)["pair_token"] == token
    with pytest.raises(pairing.PairingError) as exc:
        store.redeem(token)
    assert exc.value.code == "pair_token_used"



def test_redeem_missing_token():
    store = pairing.PairingStore()
    with pytest.raises(pairing.PairingError) as exc:
        store.redeem("")
    assert exc.value.code == "pair_token_missing"


def test_redeem_unknown_token():
    store = pairing.PairingStore()
    with pytest.raises(pairing.PairingError) as exc:
        store.redeem("0" * 32)
    assert exc.value.code == "pair_token_invalid"


def test_redeem_expired_token():
    store = pairing.PairingStore(ttl=0)
    token = store.issue()["pair_token"]
    with pytest.raises(pairing.PairingError) as exc:
        store.redeem(token)
    assert exc.value.code == "pair_token_expired"


def test_issue_caps_outstanding_tokens():
    store = pairing.PairingStore(ttl=300, cap=3)
    tokens = [store.issue()["pair_token"] for _ in range(5)]
    # 最旧的两枚被淘汰：打它们 = 不存在，最新的仍可用。
    with pytest.raises(pairing.PairingError) as exc:
        store.redeem(tokens[0])
    assert exc.value.code == "pair_token_invalid"
    assert store.redeem(tokens[-1])["pair_token"] == tokens[-1]


def test_range_rank_orders_private_ranges():
    assert pairing.range_rank("192.168.0.165") == 0
    assert pairing.range_rank("10.1.2.3") == 1
    assert pairing.range_rank("172.16.5.4") == 2
    assert pairing.range_rank("172.17.5.4") == 2


def test_range_rank_rejects_link_local_public_loopback():
    assert pairing.range_rank("169.254.1.1") == -1
    assert pairing.range_rank("8.8.8.8") == -1
    assert pairing.range_rank("127.0.0.1") == -1
    assert pairing.range_rank("not-an-ip") == -1


def test_order_candidates_pushes_virtual_nics_last():
    candidates = [
        ("192.168.0.165", "Wi-Fi"),
        ("192.168.56.1", "vEthernet (Host)"),
        ("10.0.0.9", "Ethernet"),
        ("172.16.3.2", "vEthernet (Hyper-WSL)"),
        ("169.254.7.7", "Ethernet 2"),
        ("8.8.8.8", "Ethernet"),
    ]
    assert pairing.order_candidates(candidates) == [
        "192.168.0.165", "10.0.0.9", "192.168.56.1", "172.16.3.2",
    ]


def test_order_candidates_prefers_default_route_ip():
    candidates = [("192.168.1.5", "Wi-Fi"), ("192.168.0.9", "Ethernet")]
    assert pairing.order_candidates(candidates, preferred="192.168.0.9") == [
        "192.168.0.9", "192.168.1.5",
    ]


def test_lan_candidates_are_private_and_ordered():
    ips = pairing.lan_candidates()
    assert all(pairing.range_rank(ip) >= 0 for ip in ips)
    ranks = [pairing.range_rank(ip) for ip in ips]
    assert ranks == sorted(ranks)
