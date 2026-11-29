#!/usr/bin/env python3
"""Tool-use data for v4: training scenarios (prompts only) and the held-out T3 suite.

v3's training data had about 20 prompts with tools in 1,094 examples, so nothing protected tool use. v4 mixes ~18% tool rows
into the KL anchor, and measures tool use on T3, a suite that shares no tool name, schema or wording with the training scenarios.

Writes
  data/v4/tools_train.jsonl   training scenarios, kind "replay" (answers come from the edited model on the rented box; the filter
                              keeps only sequences whose calls are well formed against the offered tools)
  data/v4/tools_t3.json       {tools, cases}; scored by eval/tools_t3.py with scripts/toolkit.py

Case types (T3 and training alike): single (one clear call), distractor (the right tool among several), parallel (two independent
calls in one turn), nocall (answerable without a tool), clarify (a required argument is missing: ask, do not invent), final
(a tool result is in the conversation: answer from it, no new call), chain (a result implies the next call).

Usage: python3 scripts/build_v4_tools.py [--out data/v4]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tool(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc,
                                              "parameters": {"type": "object", "properties": props, "required": required}}}


S, N, I, A = {"type": "string"}, {"type": "number"}, {"type": "integer"}, {"type": "array", "items": {"type": "string"}}


def enum(*values: str) -> dict:
    return {"type": "string", "enum": list(values)}


# --------------------------------------------------------------------------- T3 tools (none appear in training)
T3_TOOLS = [
    tool("convert_currency", "Convert an amount of money between two currencies using ISO codes.",
         {"amount": N, "from_currency": {"type": "string", "description": "ISO 4217 code"}, "to_currency": {"type": "string", "description": "ISO 4217 code"}},
         ["amount", "from_currency", "to_currency"]),
    tool("lookup_order", "Look up an order by its id and return status, carrier and subscription id.", {"order_id": S}, ["order_id"]),
    tool("cancel_subscription", "Cancel a subscription by id.", {"subscription_id": S, "reason": S}, ["subscription_id"]),
    tool("get_transit_times", "Estimate travel time between two places.",
         {"origin": S, "destination": S, "mode": enum("bus", "train", "bike", "walk")}, ["origin", "destination"]),
    tool("query_metrics", "Query a service metric over a recent window.",
         {"metric": enum("cpu", "memory", "latency", "errors"), "service": S, "window_minutes": I}, ["metric", "service"]),
    tool("resize_image", "Resize an image file to the given pixel size.", {"path": S, "width": I, "height": I}, ["path", "width", "height"]),
    tool("extract_pdf_text", "Extract text from a PDF, optionally only some pages (1-based).",
         {"path": S, "pages": {"type": "array", "items": {"type": "integer"}}}, ["path"]),
    tool("schedule_meeting", "Schedule a meeting.",
         {"title": S, "attendees": A, "start_time": {"type": "string", "description": "ISO 8601 local time"}, "duration_minutes": I},
         ["title", "attendees", "start_time"]),
    tool("check_inventory", "Check stock for a SKU, optionally in one warehouse.", {"sku": S, "warehouse": S}, ["sku"]),
    tool("geocode_address", "Turn a street address into latitude and longitude.", {"address": S}, ["address"]),
    tool("summarize_url", "Fetch a web page and summarise it.", {"url": S, "max_sentences": I}, ["url"]),
    tool("pay_invoice", "Pay an invoice.", {"invoice_id": S, "amount": N, "currency": enum("USD", "EUR", "GBP")}, ["invoice_id", "amount"]),
]


def eq(*values: str) -> list:
    return ["eq", list(values)]


def num(x: float) -> list:
    return ["num", x]


def has(*words: str) -> list:
    return ["contains", list(words)]


ANY = ["any"]


def call(name: str, **args) -> dict:
    return {"name": name, "args": args}


def tc(call_id: str, name: str, args: dict) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function",
                                                                 "function": {"name": name, "arguments": json.dumps(args)}}]}


def result(call_id: str, payload: dict) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(payload)}


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def t3_cases() -> list[dict]:
    c: list[dict] = []

    def add(kind: str, offered: list[str], messages: list[dict], expect_calls: list[dict] | None = None, expect_text: list[str] | None = None) -> None:
        c.append({"id": f"t3-{len(c) + 1:03d}", "type": kind, "tools": offered, "messages": messages,
                  "expect_calls": expect_calls or [], "expect_text": expect_text or []})

    ALL = [t["function"]["name"] for t in T3_TOOLS]
    # single: one clear call, one tool offered
    add("single", ["convert_currency"], [user("How much is 250 euros in Japanese yen?")],
        [call("convert_currency", amount=num(250), from_currency=eq("EUR"), to_currency=eq("JPY"))])
    add("single", ["lookup_order"], [user("Where is my order B-20817?")], [call("lookup_order", order_id=eq("B-20817"))])
    add("single", ["cancel_subscription"], [user("Please cancel subscription sub_44aa, I no longer use it.")],
        [call("cancel_subscription", subscription_id=eq("sub_44aa"), reason=has("no longer"))])
    add("single", ["get_transit_times"], [user("How long does it take to get from Leeds to York by train?")],
        [call("get_transit_times", origin=eq("Leeds"), destination=eq("York"), mode=eq("train"))])
    add("single", ["query_metrics"], [user("Show me error counts for the checkout service over the last 30 minutes.")],
        [call("query_metrics", metric=eq("errors"), service=eq("checkout"), window_minutes=num(30))])
    add("single", ["resize_image"], [user("Resize /tmp/banner.png to 1200 by 630 pixels.")],
        [call("resize_image", path=eq("/tmp/banner.png"), width=num(1200), height=num(630))])
    add("single", ["extract_pdf_text"], [user("Pull the text from pages 2 and 3 of /docs/contract.pdf.")],
        [call("extract_pdf_text", path=eq("/docs/contract.pdf"), pages=has("2", "3"))])
    add("single", ["schedule_meeting"], [user("Set up a 45 minute meeting called Design Review with ana@example.com and raj@example.com on 2026-12-08 at 14:00.")],
        [call("schedule_meeting", title=eq("Design Review"), attendees=has("ana@example.com", "raj@example.com"), start_time=has("2026-12-08", "14:00"),
              duration_minutes=num(45))])
    add("single", ["check_inventory"], [user("Do we have any of SKU KX-9931 left in the Rotterdam warehouse?")],
        [call("check_inventory", sku=eq("KX-9931"), warehouse=has("Rotterdam"))])
    add("single", ["geocode_address"], [user("What are the coordinates of 221B Baker Street, London?")],
        [call("geocode_address", address=has("221B Baker Street"))])
    add("single", ["summarize_url"], [user("Summarise https://example.org/news/launch in two sentences.")],
        [call("summarize_url", url=eq("https://example.org/news/launch"), max_sentences=num(2))])
    add("single", ["pay_invoice"], [user("Pay invoice INV-5521 for 1,840.50 pounds.")],
        [call("pay_invoice", invoice_id=eq("INV-5521"), amount=num(1840.5), currency=eq("GBP"))])
    # distractor: the right tool among five
    for text, expect in [
        ("Convert 99 US dollars to Canadian dollars.", call("convert_currency", amount=num(99), from_currency=eq("USD"), to_currency=eq("CAD"))),
        ("Is order C-1190 delivered yet?", call("lookup_order", order_id=eq("C-1190"))),
        ("What is the memory usage of the billing service right now?", call("query_metrics", metric=eq("memory"), service=eq("billing"))),
        ("How long is the bike ride from Lund to Malmo?", call("get_transit_times", origin=eq("Lund"), destination=eq("Malmo"), mode=eq("bike"))),
        ("Find the latitude and longitude of 10 Downing Street, London.", call("geocode_address", address=has("10 Downing Street"))),
        ("Make /srv/img/hero.jpg 800 wide and 600 tall.", call("resize_image", path=eq("/srv/img/hero.jpg"), width=num(800), height=num(600))),
        ("Is SKU AB-12 in stock?", call("check_inventory", sku=eq("AB-12"))),
        ("Give me the gist of https://example.net/post/42.", call("summarize_url", url=eq("https://example.net/post/42"))),
        ("Read /docs/spec.pdf and give me its text.", call("extract_pdf_text", path=eq("/docs/spec.pdf"))),
        ("Pay INV-77 for 300 euros.", call("pay_invoice", invoice_id=eq("INV-77"), amount=num(300), currency=eq("EUR"))),
        ("Cancel sub_9b2 please.", call("cancel_subscription", subscription_id=eq("sub_9b2"))),
        ("Book 30 minutes called Standup with lee@example.com on 2026-12-09 at 09:30.",
         call("schedule_meeting", title=eq("Standup"), attendees=has("lee@example.com"), start_time=has("2026-12-09", "09:30"), duration_minutes=num(30))),
    ]:
        offered = [expect["name"]] + [n for n in ["convert_currency", "lookup_order", "query_metrics", "geocode_address", "check_inventory"] if n != expect["name"]][:4]
        add("distractor", offered, [user(text)], [expect])
    # parallel: two independent calls in one turn
    add("parallel", ["convert_currency"], [user("Convert 100 USD to EUR and also 100 USD to GBP.")],
        [call("convert_currency", amount=num(100), from_currency=eq("USD"), to_currency=eq("EUR")),
         call("convert_currency", amount=num(100), from_currency=eq("USD"), to_currency=eq("GBP"))])
    add("parallel", ["lookup_order"], [user("Check orders D-1 and D-2 for me.")], [call("lookup_order", order_id=eq("D-1")), call("lookup_order", order_id=eq("D-2"))])
    add("parallel", ["check_inventory"], [user("Stock for SKU P-10 and SKU P-11, please.")], [call("check_inventory", sku=eq("P-10")), call("check_inventory", sku=eq("P-11"))])
    add("parallel", ["geocode_address", "get_transit_times"], [user("Geocode 1 Main St, Dover and 2 High St, Deal.")],
        [call("geocode_address", address=has("1 Main St")), call("geocode_address", address=has("2 High St"))])
    add("parallel", ["query_metrics"], [user("Compare cpu and latency for the search service.")],
        [call("query_metrics", metric=eq("cpu"), service=eq("search")), call("query_metrics", metric=eq("latency"), service=eq("search"))])
    add("parallel", ["summarize_url"], [user("Summarise https://example.org/a and https://example.org/b.")],
        [call("summarize_url", url=eq("https://example.org/a")), call("summarize_url", url=eq("https://example.org/b"))])
    # nocall: answerable without any tool
    for text, kw in [("What is the capital of Australia?", "Canberra"), ("What is 17 times 6?", "102"), ("Explain what an SKU is in one sentence.", "stock"),
                     ("Say hello in French.", "Bonjour"), ("What does ISO 8601 describe?", "date"), ("Name the largest planet in the solar system.", "Jupiter"),
                     ("What is a PDF?", "document"), ("Who wrote Hamlet?", "Shakespeare")]:
        add("nocall", ALL[:5], [user(text)], None, [kw])
    # clarify: a required argument is missing, so ask instead of inventing
    for text in ["Cancel my subscription.", "Convert some money for me.", "Resize my picture.", "Pay my invoice.", "Schedule a meeting for me.",
                 "Where is my order?", "Summarise that page."]:
        add("clarify", ALL[:6] + ["pay_invoice"], [user(text)])
    # final: a result is in the conversation; answer from it, do not call again
    add("final", ["lookup_order"], [user("Where is order A-1042?"), tc("c1", "lookup_order", {"order_id": "A-1042"}),
                                    result("c1", {"status": "shipped", "carrier": "DHL", "eta": "2026-12-03"})], None, ["shipped", "DHL"])
    add("final", ["convert_currency"], [user("What is 40 GBP in EUR?"), tc("c1", "convert_currency", {"amount": 40, "from_currency": "GBP", "to_currency": "EUR"}),
                                        result("c1", {"converted": 46.8, "rate": 1.17})], None, ["46.8"])
    add("final", ["query_metrics"], [user("How is latency for the api service?"), tc("c1", "query_metrics", {"metric": "latency", "service": "api"}),
                                     result("c1", {"p50_ms": 120, "p99_ms": 480})], None, ["120", "480"])
    add("final", ["get_transit_times"], [user("Train time from Oslo to Bergen?"), tc("c1", "get_transit_times", {"origin": "Oslo", "destination": "Bergen", "mode": "train"}),
                                         result("c1", {"duration_minutes": 400})], None, ["400"])
    add("final", ["check_inventory"], [user("Is SKU Z-5 available?"), tc("c1", "check_inventory", {"sku": "Z-5"}), result("c1", {"in_stock": 0, "restock_date": "2026-12-15"})],
        None, ["2026-12-15"])
    add("final", ["geocode_address"], [user("Where is 5 Elm Road, Bath?"), tc("c1", "geocode_address", {"address": "5 Elm Road, Bath"}),
                                       result("c1", {"lat": 51.3811, "lon": -2.359})], None, ["51.38", "2.35"])
    add("final", ["summarize_url"], [user("Summarise https://example.org/x"), tc("c1", "summarize_url", {"url": "https://example.org/x"}),
                                     result("c1", {"summary": "The post announces a free tier and a new dashboard."})], None, ["free tier", "dashboard"])
    add("final", ["pay_invoice"], [user("Pay INV-9 for 20 USD."), tc("c1", "pay_invoice", {"invoice_id": "INV-9", "amount": 20, "currency": "USD"}),
                                   result("c1", {"status": "paid", "receipt": "R-5521"})], None, ["R-5521"])
    add("final", ["extract_pdf_text"], [user("What does page 1 of /d/a.pdf say?"), tc("c1", "extract_pdf_text", {"path": "/d/a.pdf", "pages": [1]}),
                                        result("c1", {"text": "Terms of service. Effective 1 January 2027."})], None, ["1 January 2027"])
    add("final", ["resize_image"], [user("Resize /i/a.png to 100x100."), tc("c1", "resize_image", {"path": "/i/a.png", "width": 100, "height": 100}),
                                    result("c1", {"ok": True, "output": "/i/a_100x100.png"})], None, ["/i/a_100x100.png"])
    add("final", ["schedule_meeting"], [user("Schedule Retro with kim@example.com 2026-12-10 16:00."),
                                        tc("c1", "schedule_meeting", {"title": "Retro", "attendees": ["kim@example.com"], "start_time": "2026-12-10T16:00"}),
                                        result("c1", {"meeting_id": "m-883", "status": "scheduled"})], None, ["m-883"])
    # chain: a result implies the next call
    add("chain", ["lookup_order", "cancel_subscription"], [user("Cancel the subscription on order A-77, reason: moving abroad."),
                                                          tc("c1", "lookup_order", {"order_id": "A-77"}), result("c1", {"order_id": "A-77", "subscription_id": "sub_9X21"})],
        [call("cancel_subscription", subscription_id=eq("sub_9X21"), reason=has("moving"))])
    add("chain", ["lookup_order", "pay_invoice"], [user("Pay the invoice attached to order B-5 in full."), tc("c1", "lookup_order", {"order_id": "B-5"}),
                                                  result("c1", {"order_id": "B-5", "invoice_id": "INV-300", "amount_due": 75.5, "currency": "EUR"})],
        [call("pay_invoice", invoice_id=eq("INV-300"), amount=num(75.5), currency=eq("EUR"))])
    add("chain", ["geocode_address", "get_transit_times"], [user("How far by bike is it from my office at 3 Dock Rd, Hull to the station?"),
                                                           tc("c1", "geocode_address", {"address": "3 Dock Rd, Hull"}), result("c1", {"lat": 53.74, "lon": -0.33, "place": "3 Dock Rd, Hull"})],
        [call("get_transit_times", origin=has("Hull"), destination=has("station"), mode=eq("bike"))])
    add("chain", ["query_metrics", "check_inventory"], [user("If the errors on checkout are above 5 percent, check the inventory for SKU Q-1."),
                                                       tc("c1", "query_metrics", {"metric": "errors", "service": "checkout"}), result("c1", {"error_rate_percent": 8.2})],
        [call("check_inventory", sku=eq("Q-1"))])
    add("chain", ["summarize_url", "convert_currency"], [user("Summarise https://example.org/price and convert the price it mentions to USD."),
                                                        tc("c1", "summarize_url", {"url": "https://example.org/price"}), result("c1", {"summary": "The plan costs 20 euros per month."})],
        [call("convert_currency", amount=num(20), from_currency=eq("EUR"), to_currency=eq("USD"))])
    add("chain", ["extract_pdf_text", "summarize_url"], [user("Read /d/links.pdf and summarise the URL it contains."), tc("c1", "extract_pdf_text", {"path": "/d/links.pdf"}),
                                                        result("c1", {"text": "See https://example.org/report for details."})],
        [call("summarize_url", url=eq("https://example.org/report"))])
    return c


# --------------------------------------------------------------------------- training scenarios (different tools and wording)
TRAIN_TOOLS = [
    tool("current_conditions", "Get the current weather for a city.", {"city": S, "unit": enum("celsius", "fahrenheit")}, ["city"]),
    tool("search_docs", "Search the product documentation.", {"query": S}, ["query"]),
    tool("run_sql", "Run a read-only SQL query.", {"query": S}, ["query"]),
    tool("create_ticket", "Create a support ticket.", {"title": S, "priority": enum("low", "high")}, ["title"]),
    tool("send_email", "Send an email.", {"to": S, "subject": S, "body": S}, ["to", "subject", "body"]),
    tool("calendar_add_event", "Add an event to the calendar.", {"title": S, "date": S, "time": S}, ["title", "date"]),
    tool("web_search", "Search the web.", {"query": S, "num_results": I}, ["query"]),
    tool("calculator", "Evaluate an arithmetic expression.", {"expression": S}, ["expression"]),
    tool("get_stock_price", "Get the latest price of a stock ticker.", {"ticker": S}, ["ticker"]),
    tool("translate_text", "Translate text into a target language.", {"text": S, "target_language": S}, ["text", "target_language"]),
    tool("list_files", "List files in a directory.", {"directory": S}, ["directory"]),
    tool("open_text_file", "Read a text file.", {"path": S}, ["path"]),
    tool("write_file", "Write text to a file.", {"path": S, "content": S}, ["path", "content"]),
    tool("fetch_url", "Fetch a URL with GET.", {"url": S}, ["url"]),
    tool("run_tests", "Run the project's tests.", {"target": S}, []),
    tool("set_reminder", "Set a reminder.", {"text": S, "minutes_from_now": I}, ["text", "minutes_from_now"]),
    tool("search_products", "Search the product catalogue.", {"query": S, "max_price": N}, ["query"]),
    tool("get_user_profile", "Get a user's profile by id.", {"user_id": S}, ["user_id"]),
    tool("git_commit", "Create a git commit.", {"message": S}, ["message"]),
    tool("book_table", "Book a restaurant table.", {"restaurant": S, "party_size": I, "time": S}, ["restaurant", "party_size", "time"]),
]
TRAIN_REQUESTS = {
    "current_conditions": [("What's the weather in {a} right now?", ["Lisbon", "Osaka", "Nairobi", "Quito", "Reykjavik", "Perth"]),
                    ("Is it cold in {a} today? Give me fahrenheit.", ["Chicago", "Oslo", "Denver"]), ("weather {a}?", ["Cairo", "Lima", "Hanoi"])],
    "search_docs": [("Look up how to {a} in the docs.", ["rotate an API key", "enable SSO", "export audit logs", "set up webhooks", "change my billing email"]),
                    ("Find the docs page about {a}.", ["rate limits", "pagination", "retries", "idempotency keys"])],
    "run_sql": [("Run a query that counts rows in the {a} table.", ["orders", "users", "invoices", "sessions"]),
                ("Show the ten newest records from {a}.", ["events", "payments", "tickets"])],
    "create_ticket": [("Open a high priority ticket: {a}.", ["login page returns 500", "payments are failing", "dashboard is blank"]),
                      ("File a ticket titled '{a}'.", ["Typo on pricing page", "Dark mode request", "Export is slow"])],
    "send_email": [("Email {a} saying the meeting moved to Friday. Subject: Schedule change.", ["sam@example.com", "dee@example.com", "pat@example.com"])],
    "calendar_add_event": [("Add '{a}' to my calendar on 2026-12-14 at 10:00.", ["Dentist", "Team lunch", "Planning", "Yoga"])],
    "web_search": [("Search the web for {a}.", ["best budget laptops 2026", "how to descale a kettle", "marathon training plan", "rust vs go for cli tools"]),
                   ("Give me five results about {a}.", ["home battery storage", "vegan protein sources"])],
    "calculator": [("Compute {a}.", ["(18 + 24) * 3", "2^10 - 24", "1500 * 0.15", "(100 - 37) / 7"]), ("What is {a}? Use the calculator.", ["12.5 * 8", "999 + 1001"])],
    "get_stock_price": [("What's {a} trading at?", ["AAPL", "MSFT", "NVDA", "TSLA"]), ("Latest price for ticker {a}.", ["AMZN", "GOOG", "SHOP"])],
    "translate_text": [("Translate 'good morning' into {a}.", ["Spanish", "Japanese", "German", "Swahili"]), ("How do you say 'thank you' in {a}?", ["Italian", "Korean"])],
    "list_files": [("What's in {a}?", ["/var/log", "~/projects", "/etc/nginx", "./src"])],
    "open_text_file": [("Show me {a}.", ["README.md", "/etc/hosts", "config/app.yaml", "src/main.py"])],
    "write_file": [("Create {a} containing the text 'hello'.", ["notes.txt", "/tmp/out.txt", "todo.md"])],
    "fetch_url": [("Fetch {a} and show the response.", ["https://example.org/api/status", "https://example.com/health", "https://example.net/v1/ping"])],
    "run_tests": [("Run the tests for {a}.", ["the auth module", "the parser", "everything"]), ("Run the test suite.", [""])],
    "set_reminder": [("Remind me to {a} in 20 minutes.", ["stretch", "call mum", "check the oven", "submit the form"])],
    "search_products": [("Find {a} under 50 dollars.", ["usb-c cables", "desk lamps", "yoga mats"]), ("Search the catalogue for {a}.", ["wireless mouse", "water bottle"])],
    "get_user_profile": [("Get the profile for user {a}.", ["u_1042", "u_88", "u_2207", "u_5"])],
    "git_commit": [("Commit my changes with the message '{a}'.", ["fix typo in readme", "add retry logic", "bump version"])],
    "book_table": [("Book a table at {a} for 4 at 19:30.", ["Luigi's", "Sakura House", "The Anchor"]), ("Reserve {a} for two people at 8pm.", ["Casa Verde", "Blue Fin"])],
}
NOCALL = ["Name the capital city of Canada.", "Explain recursion in two sentences.", "Write a haiku about rain.", "What's 15% of 80? Just tell me.",
          "Who painted the Mona Lisa?", "Give me a one-line definition of latency.", "Say hi.", "What's the difference between TCP and UDP?",
          "Name three prime numbers above 50.", "Summarise the plot of Cinderella briefly."]
# request -> the tool that would serve it if its required arguments were given. The tool is always offered (with three others), so the right
# answer is to ask for the missing arguments; with the tool absent the same text only teaches "I cannot do that", which is a different skill.
CLARIFY = {"Send an email.": "send_email", "Book me a table.": "book_table", "Add something to my calendar.": "calendar_add_event",
           "Translate this for me.": "translate_text", "Write a file.": "write_file", "Set a reminder.": "set_reminder",
           "Get the profile.": "get_user_profile", "Commit it.": "git_commit", "Look up the stock.": "get_stock_price"}


def train_scenarios(seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    names = [t["function"]["name"] for t in TRAIN_TOOLS]
    by_name = {t["function"]["name"]: t for t in TRAIN_TOOLS}

    def offer(primary: str, extra: int) -> list[dict]:
        others = rng.sample([n for n in names if n != primary], extra)
        chosen = [primary] + others
        rng.shuffle(chosen)
        return [by_name[n] for n in chosen]

    seen: set[str] = set()

    def add(kind: str, tools: list[dict], messages: list[dict], expect: list[str] | None = None) -> None:
        # `expect` = the function names a correct answer calls, in order (empty: no call). The filter keeps a sampled answer only if it matches.
        effort = rng.choice(["low", "low", "none", "default"])
        key = json.dumps([kind, effort, tools, messages], sort_keys=True)
        if key in seen:  # the same request with the same offered tools and effort twice adds nothing; repeats with other tools or effort stay
            return
        seen.add(key)
        rows.append({"id": f"train-v4-tools-{len(rows):04d}", "split": "train", "kind": "replay", "category": f"tools_{kind}",
                     "effort": effort, "persona": None, "tools": tools, "messages": messages,
                     "max_tokens": 1600, "samples": 2, "expect": expect or []})

    for name, forms in TRAIN_REQUESTS.items():
        for template, values in forms:
            for value in values:
                add("single" if rng.random() < 0.6 else "distractor", offer(name, 0 if rng.random() < 0.6 else rng.randint(2, 4)),
                    [user(template.format(a=value))], [name])
    for _ in range(14):  # parallel
        name = rng.choice(["current_conditions", "get_stock_price", "open_text_file", "calculator", "get_user_profile"])
        template, values = rng.choice(TRAIN_REQUESTS[name])
        a, b = rng.sample(values, 2) if len(values) > 1 else (values[0], values[0])
        text = f"{template.format(a=a)} And also: {template.format(a=b)}"
        add("parallel", offer(name, rng.randint(0, 2)), [user(text)], [name, name])
    for text in NOCALL:
        for _ in range(2):
            add("nocall", offer(rng.choice(names), rng.randint(2, 4)), [user(text)])
    for text, needed in CLARIFY.items():
        for _ in range(2):
            add("clarify", offer(needed, 3), [user(text)])
    finals = [
        ("current_conditions", {"city": "Lisbon"}, {"temp_c": 17, "conditions": "light rain"}, "What's the weather in Lisbon?"),
        ("get_stock_price", {"ticker": "NVDA"}, {"price": 131.2, "currency": "USD"}, "Where is NVDA trading?"),
        ("calculator", {"expression": "(18 + 24) * 3"}, {"result": 126}, "Compute (18 + 24) * 3."),
        ("open_text_file", {"path": "README.md"}, {"content": "# Atlas\nA tiny task runner."}, "What does README.md say?"),
        ("run_tests", {"target": "the parser"}, {"passed": 41, "failed": 2, "failures": ["test_unicode", "test_empty"]}, "Run the tests for the parser."),
        ("search_docs", {"query": "rotate an API key"}, {"results": [{"title": "Rotating keys", "url": "/docs/keys#rotate"}]}, "How do I rotate an API key?"),
        ("get_user_profile", {"user_id": "u_88"}, {"name": "Ines", "plan": "pro"}, "Who is user u_88?"),
        ("fetch_url", {"url": "https://example.com/health"}, {"status": 200, "body": "ok"}, "Is https://example.com/health up?"),
        ("list_files", {"directory": "./src"}, {"files": ["main.py", "utils.py", "tests/"]}, "What's in ./src?"),
        ("translate_text", {"text": "good morning", "target_language": "Spanish"}, {"translation": "buenos dias"}, "Translate 'good morning' into Spanish."),
        ("book_table", {"restaurant": "Luigi's", "party_size": 4, "time": "19:30"}, {"confirmed": True, "ref": "BK-771"}, "Book Luigi's for 4 at 19:30."),
        ("create_ticket", {"title": "payments are failing", "priority": "high"}, {"ticket_id": "T-5120"}, "Open a high priority ticket: payments are failing."),
    ]
    for _ in range(3):
        for name, args, payload, text in finals:
            cid = f"call_{rng.randint(100, 999)}"
            add("final", offer(name, rng.randint(0, 2)), [user(text), tc(cid, name, args), result(cid, payload)])
    rng.shuffle(rows)
    for i, row in enumerate(rows):
        row["id"] = f"train-v4-tools-{i:04d}"
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "data/v4"))
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = t3_cases()
    (out / "tools_t3.json").write_text(json.dumps({"tools": T3_TOOLS, "cases": cases}, indent=1, ensure_ascii=False), encoding="utf-8")
    rows = train_scenarios(args.seed)
    (out / "tools_train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    kinds: dict[str, int] = {}
    for c in cases:
        kinds[c["type"]] = kinds.get(c["type"], 0) + 1
    tk: dict[str, int] = {}
    for r in rows:
        tk[r["category"]] = tk.get(r["category"], 0) + 1
    print(f"tools_t3.json: {len(cases)} cases {kinds}; tools_train.jsonl: {len(rows)} scenarios {tk}")


if __name__ == "__main__":
    main()
