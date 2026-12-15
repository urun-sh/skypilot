"""Behavioral tests for the Ornn MCP client (sky/adaptors/ornn.py).

These exercise actual client calls through the injectable transport — not
source-text inspection — so a regression fails with a behavior mismatch.
The wire contract asserted here is the provider's own (JSON-RPC 2.0 over
HTTP, SSE-or-JSON envelopes, ``content[0].text`` inner JSON, confirm-gated
mutations, OAuth ``refresh_token`` grant with client_secret_post and BOTH
tokens rotating) as receipted 2026-10-08 on ENG-541.

The first client call consumes, in order: one OAuth refresh (form-encoded
POST against the token endpoint), one ``initialize`` result, and one
``notifications/initialized`` response (ignored) — ``_tool_script`` builds
that prefix so the scripted tool responses start after the handshake.
"""

import json
import unittest
from unittest import mock

from sky.adaptors import ornn as api


def _token_response(status=200,
                    access="acc-1",
                    refresh="ref-2",
                    expires_in=3600):
    return status, json.dumps({
        "access_token": access,
        "refresh_token": refresh,
        "expires_in": expires_in,
        "token_type": "Bearer",
    }).encode("utf-8")


def _mcp_result(payload, is_error=False):
    """A tools/call result envelope whose content[0].text is inner JSON
    (or a bare refusal token)."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return 200, json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "content": [{
                "type": "text",
                "text": text
            }],
            "isError": is_error,
        },
    }).encode("utf-8")


def _sse_mcp_result(payload):
    """The same tools/call result delivered as SSE ``data:`` lines."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    envelope = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "content": [{
                "type": "text",
                "text": text
            }]
        },
    }
    return 200, ("data: " + json.dumps(envelope) + "\n\n").encode("utf-8")


def _tool_script(*tool_responses, access="acc-1", refresh="ref-2"):
    """[refresh, initialize, initialized-notification] + tool responses."""
    return ([_token_response(access=access, refresh=refresh)] +
            [_mcp_result({}), _mcp_result({})] + list(tool_responses))


class _Transport:
    """Scripted transport: pops one canned response per call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, url, headers, payload):
        self.calls.append({
            "method": method,
            "url": url,
            "headers": headers,
            "payload": payload,
        })
        return self.responses.pop(0)


def _client(responses, **kwargs):
    transport = _Transport(responses)
    credentials = api.OrnnCredentials("cid-1", "sec-1", "ref-1")
    client = api.OrnnClient(credentials, transport=transport, **kwargs)
    return client, transport


class TestHandshakeAndAuth(unittest.TestCase):

    def test_refresh_grant_form_and_rotation(self):
        client, transport = _client(
            _tool_script(_mcp_result({"orderBooks": []}),
                         access="acc-new",
                         refresh="ref-new"))
        client.list_spot_books()
        # 1) The FIRST call is the OAuth refresh against the token endpoint
        #    (not the MCP endpoint), form-encoded, client_secret_post.
        first = transport.calls[0]
        self.assertEqual(first["method"], "POST")
        self.assertTrue(first["url"].startswith(api.TOKEN_URL))
        body = dict(
            pair.split("=")
            for pair in first["payload"].decode("utf-8").split("&"))
        self.assertEqual(body["grant_type"], "refresh_token")
        self.assertEqual(body["client_id"], "cid-1")
        self.assertEqual(body["client_secret"], "sec-1")
        self.assertEqual(body["refresh_token"], "ref-1")
        # 2) BOTH tokens rotated in the credential object (the old refresh
        #    token is single-use by contract; never reused).
        self.assertEqual(client._credentials._refresh_token, "ref-new")
        # 3) The tool call carries the NEW access token; the secret and the
        #    spent refresh token never ride the URL or the JSON-RPC body.
        tool_call = transport.calls[-1]
        self.assertEqual(tool_call["url"], api.MCP_BASE)
        self.assertEqual(tool_call["headers"]["Authorization"],
                         "Bearer acc-new")
        self.assertNotIn("sec-1", tool_call["url"])
        self.assertNotIn("ref-1", tool_call["url"])
        self.assertNotIn("sec-1", tool_call["payload"].decode("utf-8"))

    def test_refresh_refusal_is_auth_error(self):
        # A broken refresh chain (HTTP 401/400 from the token endpoint) is
        # an auth failure naming the rotation, never a token value.
        client, _ = _client([(401, b'{"error": "invalid_client"}')])
        with self.assertRaises(api.OrnnAuthError) as ctx:
            client.list_spot_books()
        self.assertIn("refresh token chain", str(ctx.exception))
        self.assertNotIn("ref-1", str(ctx.exception))

    def test_credential_blob_from_env(self):
        blob = json.dumps({
            "client_id": "c",
            "client_secret": "s",
            "refresh_token": "r"
        })
        with mock.patch.dict(api.os.environ, {api.CREDENTIALS_ENV: blob}):
            credentials = api.OrnnCredentials.from_env()
        self.assertEqual(credentials._client_id, "c")
        self.assertEqual(credentials._client_secret, "s")
        self.assertEqual(credentials._refresh_token, "r")

    def test_incomplete_credential_refused(self):
        # A refresh-token-only env CANNOT refresh (the exchange requires
        # client_id + client_secret) — refuse at construction, never at
        # 401 o'clock.
        blob = json.dumps({"refresh_token": "r"})
        with mock.patch.dict(api.os.environ, {api.CREDENTIALS_ENV: blob}):
            with self.assertRaises(api.OrnnAuthError):
                api.OrnnCredentials.from_env()

    def test_missing_credential_refused(self):
        env = {
            k: v for k, v in api.os.environ.items() if k != api.CREDENTIALS_ENV
        }
        with mock.patch.dict(api.os.environ, env, clear=True):
            with mock.patch("pathlib.Path.is_file", return_value=False):
                with self.assertRaises(api.OrnnAuthError) as ctx:
                    api.OrnnCredentials.from_env()
                self.assertIn(api.CREDENTIALS_ENV, str(ctx.exception))


class TestToolCalls(unittest.TestCase):

    def test_v2_bid_preview_and_confirm_shapes(self):
        """v2 (measured 2026-11-06): without confirm the call is the FREE
        market_quote (the v1 confirm-gate is gone server-side — the quote
        rebuilds the launch-refusal floor); with confirm it is the LIVE
        market_bid, camelCase, nodes not gpus, and NO confirm key ever
        leaves the client."""
        client, transport = _client(
            _tool_script(
                _mcp_result({"nodes": [{
                    "gpusPerNode": 1
                }]}),
                _mcp_result({
                    "order": {
                        "orderId": "o1",
                        "status": "filled",
                        "fillIds": ["f1"]
                    }
                }),
            ))
        client.place_spot_bid("nvidia_rtx_pro_6000",
                              nodes=1,
                              sale_type="on-demand",
                              idempotency_key="k",
                              confirm=False)
        preview_call = json.loads(transport.calls[-1]["payload"])["params"]
        self.assertEqual(preview_call["name"], "market_quote")
        self.assertEqual(preview_call["arguments"], {
            "gpuSlug": "nvidia_rtx_pro_6000",
            "nodes": 1,
            "saleType": "on-demand",
        })
        client.place_spot_bid("nvidia_rtx_pro_6000",
                              nodes=1,
                              sale_type="on-demand",
                              idempotency_key="k",
                              confirm=True)
        bid_call = json.loads(transport.calls[-1]["payload"])["params"]
        self.assertEqual(bid_call["name"], "market_bid")
        self.assertEqual(
            bid_call["arguments"], {
                "gpuSlug": "nvidia_rtx_pro_6000",
                "nodes": 1,
                "saleType": "on-demand",
                "idempotencyKey": "k",
            })
        self.assertNotIn("confirm", bid_call["arguments"])

    def test_json_payload_parsed_from_content_text(self):
        client, _ = _client(
            _tool_script(
                _mcp_result({
                    "reservations": [{
                        "reservationId": "r-1",
                        "status": "active"
                    }]
                })))
        rows = client.list_reservations()
        self.assertEqual(rows[0]["reservationId"], "r-1")

    def test_sse_envelope_parsed(self):
        client, _ = _client(
            _tool_script(
                _sse_mcp_result(
                    {"nodes": [{
                        "ip": "5.78.29.40",
                        "name": "Node 1"
                    }]})))
        nodes = client.show_access("r-1")
        self.assertEqual(nodes[0]["ip"], "5.78.29.40")

    def test_v2_catalog_tool_names_and_args(self):
        """API v2 renamed the catalog surface: market_books and
        listings_list (state=available by default) — never the v1
        ornn_spot_books/ornn_schedules_list names the server dropped."""
        client, transport = _client(
            _tool_script(_mcp_result({"orderBooks": []}),
                         _mcp_result({"listings": []})))
        client.list_spot_books()
        client.list_schedules()
        tool_calls = [
            json.loads(c["payload"])["params"]
            for c in transport.calls
            if b"tools/call" in c["payload"]
        ]
        self.assertEqual([tc["name"] for tc in tool_calls],
                         ["market_books", "listings_list"])
        self.assertEqual(tool_calls[1]["arguments"], {
            "state": "available",
            "limit": 100,
        })

    def test_v2_listings_pages_are_drained(self):
        """A cursor page is a page, not the listing set: the cross-check
        reasons over every available listing, never a truncated page."""
        client, transport = _client(
            _tool_script(
                _mcp_result({
                    "listings": [{
                        "gpuSlug": "a"
                    }],
                    "nextCursor": "p2"
                }),
                _mcp_result({"listings": [{
                    "gpuSlug": "b"
                }]}),
            ))
        rows = client.list_schedules()
        self.assertEqual([r["gpuSlug"] for r in rows], ["a", "b"])
        second_page_args = json.loads(
            transport.calls[-1]["payload"])["params"]["arguments"]
        self.assertEqual(second_page_args["cursor"], "p2")

    def test_v2_listings_empty_page_with_cursor_keeps_draining(self):
        # Mid-scan pages can be empty; the cursor, not the page, decides
        # whether the scan is over.
        client, _ = _client(
            _tool_script(
                _mcp_result({
                    "listings": [],
                    "nextCursor": "p2"
                }),
                _mcp_result({"listings": [{
                    "gpuSlug": "a"
                }]}),
            ))
        rows = client.list_schedules()
        self.assertEqual([r["gpuSlug"] for r in rows], ["a"])

    def test_v2_listings_repeated_cursor_is_a_protocol_error(self):
        # A server cursor loop is a provider fault, never a listing set.
        client, _ = _client(
            _tool_script(
                _mcp_result({
                    "listings": [],
                    "nextCursor": "p2"
                }),
                _mcp_result({
                    "listings": [],
                    "nextCursor": "p2"
                }),
            ))
        with self.assertRaises(api.OrnnMcpProtocolError):
            client.list_schedules()

    def test_v2_listings_page_limit_is_a_protocol_error(self):
        # Draining forever with a cursor still remaining is a truncation:
        # refuse to reason from it.
        pages = [
            _mcp_result({
                "listings": [{
                    "gpuSlug": "x"
                }],
                "nextCursor": f"p{i}"
            }) for i in range(api._LISTINGS_MAX_PAGES + 1)
        ]
        client, _ = _client(_tool_script(*pages))
        with self.assertRaises(api.OrnnMcpProtocolError):
            client.list_schedules()

    def test_v2_market_books_wrong_shape_is_protocol_error(self):
        # Never a silently empty list that reads as "no capacity".
        client, _ = _client(_tool_script(_mcp_result({"orderBooks": {}})))
        with self.assertRaises(api.OrnnMcpProtocolError):
            client.list_spot_books()

    def test_list_shapes_guarded(self):
        # A wrong-shaped payload is a protocol error, never a silently
        # empty list that reads as "no capacity".
        client, _ = _client(_tool_script(_mcp_result({"reservations": {}})))
        with self.assertRaises(api.OrnnMcpProtocolError):
            client.list_reservations()


class TestRefusals(unittest.TestCase):
    """A refusal body must reach the consumer verbatim and typed."""

    def _refusal(self, text):
        return _client(_tool_script(_mcp_result(text, is_error=True)))

    def test_image_required_is_typed_and_never_retried(self):
        client, transport = self._refusal("image_required")
        with self.assertRaises(api.OrnnImageBlockedError) as ctx:
            client.activate_access("r-1", ["k-1"])
        self.assertIn("image_required", str(ctx.exception))

        # Never retried: exactly one activate call hit the wire (the
        # form-encoded OAuth refresh payload is not JSON-RPC — skip it).
        def _jsonrpc(call):
            try:
                body = json.loads(call["payload"])
            except (ValueError, TypeError):
                return None
            return body if isinstance(body, dict) else None

        activates = [
            c for c in transport.calls
            if (_jsonrpc(c) or {}).get("method") == "tools/call" and (_jsonrpc(
                c) or {}).get("params", {}).get("name") == "access_activate"
        ]
        self.assertEqual(len(activates), 1)

    def test_not_found_is_typed(self):
        client, _ = self._refusal("not_found")
        with self.assertRaises(api.OrnnNotFoundError):
            client.show_reservation("r-gone")

    def test_input_validation_is_loud(self):
        client, _ = self._refusal(
            "Input validation error: gpuSlug: expected string")
        with self.assertRaises(api.OrnnInputError) as ctx:
            client.get_spot_book("bad-slug")
        self.assertIn("expected string", str(ctx.exception))

    def test_unmapped_body_preserved_verbatim(self):
        # Funding refusals, cli_route_not_allowed and every unmapped body
        # stay distinguishable verbatim.
        client, _ = self._refusal("insufficient_credits")
        with self.assertRaises(api.OrnnError) as ctx:
            client.place_spot_bid("nvidia_rtx_pro_6000", nodes=1, confirm=True)
        self.assertIn("insufficient_credits", str(ctx.exception))

    def test_jsonrpc_error_level_is_protocol_error(self):
        # The JSON-RPC envelope's own error (below the tool's isError)
        # carries the provider body verbatim, typed.
        client, _ = _client([
            _token_response(),
            (200,
             json.dumps({
                 "jsonrpc": "2.0",
                 "id": 1,
                 "error": {
                     "code": -32000,
                     "message": "cli_route_not_allowed"
                 },
             }).encode("utf-8")),
        ])
        with self.assertRaises(api.OrnnMcpProtocolError) as ctx:
            client.list_spot_books()
        self.assertIn("cli_route_not_allowed", str(ctx.exception))


class TestHTTPLayer(unittest.TestCase):

    def test_401_is_auth_error_without_token(self):
        client, _ = _client(_tool_script((401, b'{"error": "invalid"}')))
        with self.assertRaises(api.OrnnAuthError) as ctx:
            client.list_spot_books()
        self.assertNotIn("Bearer", str(ctx.exception))
        self.assertNotIn("acc-1", str(ctx.exception))

    def test_429_backs_off_bounded_then_raises(self):
        client, _ = _client(_tool_script(*[(429, b"slow down")] * 4),
                            sleep=mock.Mock())
        with self.assertRaises(api.OrnnRateLimitedError):
            client.list_spot_books()
        # Three bounded backoffs (no documented limit on the MCP surface),
        # then a loud failure — never a silent empty answer.
        self.assertEqual(client._sleep.call_count, api.MAX_RATE_LIMIT_RETRIES)
        for call in client._sleep.call_args_list:
            self.assertLessEqual(call.args[0], api.MAX_RETRY_AFTER_S)

    def test_empty_body_on_500_still_raises(self):
        # A 5xx with an empty body must raise, never read as "done" while
        # the server keeps billing (CodeRabbit on the Latitude PR).
        client, _ = _client(_tool_script((500, b"")))
        with self.assertRaises(api.OrnnError):
            client.list_spot_books()

    def test_non_json_success_body_is_protocol_error(self):
        client, _ = _client(_tool_script((200, b"<html>gateway</html>")))
        with self.assertRaises(api.OrnnError):
            client.list_spot_books()


class TestWaitUntilReady(unittest.TestCase):

    def _poll_pair(self, reservation_status="active", target=None):
        """One wait loop = reservations_show + storage_targets (the
        v2 MEASURED poll order — access_show is not in the loop: it
        stays empty for VM-mode reservations even with the box up)."""
        return [
            _mcp_result({
                "reservationId": "r1",
                "status": reservation_status
            }),
            _mcp_result({"targets": [] if target is None else [target]}),
        ]

    _READY_TARGET = {
        "id": "r1",
        "reservationIds": ["r1"],
        "nodeUsername": "ubuntu",
        "nodeCount": 1,
        "gpuCount": 1,
        "status": "active",
        "nodes": [{
            "ip": "5.78.29.40",
            "name": "Node 1",
            "reservationId": "r1"
        }],
    }

    def test_ready_when_the_node_address_surfaces(self):
        script = _tool_script(
            *(self._poll_pair("active") +
              self._poll_pair("active", target=self._READY_TARGET)))
        client, _ = _client(script)
        target = client.wait_until_ready("r1",
                                         timeout_s=60,
                                         poll_interval_s=5,
                                         sleep=lambda s: None)
        self.assertEqual(target["nodeUsername"], "ubuntu")

    def test_cancelled_reservation_fails_closed(self):
        client, _ = _client(_tool_script(*self._poll_pair("cancelled")))
        with self.assertRaises(api.OrnnCapacityRefusedError):
            client.wait_until_ready("r1",
                                    timeout_s=60,
                                    poll_interval_s=5,
                                    sleep=lambda s: None)

    def test_completed_without_a_node_fails_closed(self):
        # The 2026-10-08 wedge class: completed + no node target is a
        # dead reservation, never an endless wait.
        client, _ = _client(
            _tool_script(*self._poll_pair("completed", target=None)))
        with self.assertRaises(api.OrnnError) as ctx:
            client.wait_until_ready("r1",
                                    timeout_s=60,
                                    poll_interval_s=5,
                                    sleep=lambda s: None)
        self.assertIn("wedge", str(ctx.exception).lower())

    def test_deadline_fails_closed(self):
        client, _ = _client(_tool_script(*self._poll_pair("active") * 10))
        clock = {"t": 0.0}
        with self.assertRaises(api.OrnnError) as ctx:
            client.wait_until_ready(
                "r1",
                timeout_s=30,
                poll_interval_s=5,
                sleep=lambda s: clock.__setitem__("t", clock["t"] + s),
                now=lambda: clock["t"])
        self.assertIn("refusing to wait longer", str(ctx.exception))

    def _pending_target(self):
        # v2 mid-provision: a target row exists but carries no node ip
        # yet (MEASURED shape: nodes[] fills within minutes of activate).
        return {
            "id": "r1",
            "reservationIds": ["r1"],
            "nodeUsername": "ubuntu",
            "nodes": [],
        }

    def test_addressless_target_is_polled_through(self):
        # fill→boot window: a target row without an address is a poll
        # signal, not a verdict; the wait polls through it within the
        # deadline and succeeds once the address surfaces.
        script = _tool_script(*([
            _mcp_result({
                "reservationId": "r1",
                "status": "active"
            }),
            _mcp_result({"targets": [self._pending_target()]})
        ] * 3 + [
            _mcp_result({
                "reservationId": "r1",
                "status": "active"
            }),
            _mcp_result({"targets": [self._READY_TARGET]})
        ]))
        client, _ = _client(script)
        target = client.wait_until_ready("r1",
                                         timeout_s=60,
                                         poll_interval_s=5,
                                         sleep=lambda s: None)
        self.assertEqual(target["nodeUsername"], "ubuntu")

    def test_other_targets_refusals_stay_fatal(self):
        # Only an addressless target ROW is a poll signal; any other
        # storage_targets refusal must stay loud, typed, and immediate —
        # never a silent endless wait on a dead reservation.
        script = _tool_script(
            _mcp_result({
                "reservationId": "r1",
                "status": "active"
            }), _mcp_result("some unrelated refusal", is_error=True))
        client, _ = _client(script)
        with self.assertRaises(api.OrnnError) as ctx:
            client.wait_until_ready("r1",
                                    timeout_s=60,
                                    poll_interval_s=5,
                                    sleep=lambda s: None)
        self.assertIn("some unrelated refusal", str(ctx.exception))


class TestTargetNodeEndpoint(unittest.TestCase):
    """The v2 MEASURED SSH surface: storage_targets carries the node ip
    and the target's nodeUsername ('ubuntu', 2026-11-06) — no port, no
    per-machine user."""

    def test_ip_and_username_parsed(self):
        ip, user = api.OrnnClient.target_node_endpoint({
            "nodeUsername": "ubuntu",
            "nodes": [{
                "ip": "5.78.29.40",
                "name": "Node 1"
            }],
        })
        self.assertEqual(ip, "5.78.29.40")
        self.assertEqual(user, "ubuntu")

    def test_ipless_target_is_protocol_error(self):
        # Never a guessed address for a box that is billing.
        with self.assertRaises(api.OrnnMcpProtocolError):
            api.OrnnClient.target_node_endpoint({
                "nodeUsername": "ubuntu",
                "nodes": [{
                    "name": "Node 1"
                }],
            })

    def test_userless_target_is_protocol_error(self):
        with self.assertRaises(api.OrnnMcpProtocolError):
            api.OrnnClient.target_node_endpoint({
                "nodes": [{
                    "ip": "5.78.29.40"
                }],
            })


if __name__ == "__main__":
    unittest.main()
