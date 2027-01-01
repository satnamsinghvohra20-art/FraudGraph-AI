"""Exercise the real FastAPI console against the bundled synthetic sample."""
from playwright.sync_api import expect, sync_playwright


with sync_playwright() as pw:
    browser = pw.chromium.launch()
    for width in (1440, 390):
        page = browser.new_page(viewport={"width": width, "height": 900})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda message: print(message.text) if message.type == "error" else None)
        page.on("response", lambda response: errors.append((response.url, response.status))
                if response.status >= 400 and "/api/" in response.url else None)
        page.goto("http://127.0.0.1:8000/")
        expect(page.locator("#source")).to_contain_text("No transactions")
        expect(page.locator("#connection")).to_have_text("Setup required")
        expect(page.locator("#sync")).to_be_disabled()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        content = "transaction_id,timestamp,source_account,destination_account,amount,currency\n"
        content += "".join(f"t{i},2026-01-01 11:{i:02}:00,001,002,10,INR\n" for i in range(20))
        page.locator("#file").set_input_files({"name": "ledger.csv", "mimeType": "text/csv", "buffer": content.encode()})
        page.locator("#analyze").click()
        expect(page.locator("#count")).to_have_text("20")
        expect(page.locator("#flags")).to_have_text("19")
        expect(page.locator("#rows")).to_contain_text("001")
        page.locator("#model").click()
        expect(page.locator("#model-result")).to_contain_text("Sorted by anomaly", timeout=15000)
        page.locator("#append").click()
        page.locator("#file").set_input_files({"name": "again.csv", "mimeType": "text/csv", "buffer": content.encode()})
        page.locator("#analyze").click()
        expect(page.locator("#message")).to_contain_text("repeated")
        expect(page.locator("#count")).to_have_text("20")
        # Exercise each mode without sending merchant credentials to a provider.
        page.route("**/api/v1/sources", lambda route: route.fulfill(json={"test": True, "live": True}))
        for mode in ("test", "live"):
            def snapshot(route):
                assert route.request.headers.get("authorization") == "Bearer fixture-" + mode
                assert route.request.method == "GET"
                payments = [
                    dict(ref="pay_1", amount=12500, refunded=2500, status="captured", method="upi"),
                    dict(ref="pay_2", amount=30000, refunded=0, status="failed", method="card"),
                    dict(ref="pay_3", amount=7500, refunded=7500, status="refunded", method="netbanking"),
                    dict(ref="pay_4", amount=10000, refunded=0, status="authorized", method="wallet"),
                ]
                for item in payments:
                    item.update({"from": None, "to": "Merchant", "ms": 1799999999000})
                route.fulfill(json={"payments": payments, "mode": mode, "non_inr": 0,
                                    "retrieved": "2027-01-01T00:00:00Z"})

            page.route("**/api/v1/merchant/" + mode + "**", snapshot)
            page.reload()
            page.locator("#mode").select_option(mode)
            page.locator("#token").fill("fixture-" + mode)
            page.locator("#sync").click()
            expect(page.locator("#source")).to_contain_text(mode.upper())
            expect(page.locator("#token")).to_have_value("")
            expect(page.locator("#out")).to_contain_text("200.00")
            expect(page.locator("#incoming")).to_contain_text("100.00")
            page.locator("#status").select_option("failed")
            expect(page.locator("#rows tr")).to_have_count(1)
            expect(page.locator("#rows")).to_contain_text("pay_2")
            page.locator("#rows select").first.select_option("Reviewed")
            page.locator("#refresh").click()
            page.locator("#token").fill("fixture-" + mode)
            page.locator("#sync").click()
            expect(page.locator("#gateway")).to_be_hidden()
            page.locator("#filter").select_option("reviewed")
            expect(page.locator("#rows tr")).to_have_count(1)
            expect(page.locator("#rows")).to_contain_text("pay_2")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.goto("http://127.0.0.1:8000/demo")
        expect(page.locator("#mode-badge")).to_contain_text("Connected")
        expect(page.locator("#ds-badge")).to_have_text("Demo data")
        account = page.locator(".account b").first.inner_text()
        page.locator(".account").first.click()
        expect(page.locator("#alert-search")).to_have_value(account)
        expect(page.locator("#alerts-table tbody")).to_contain_text(account)
        page.locator("#alerts-table tbody button").first.click()
        expect(page.locator("#panel-title")).to_contain_text(account)
        page.locator('[data-tab="overview"]').click()
        page.locator(".risk-line").first.click()
        expect(page.locator("#alert-tier")).to_have_value("CRITICAL")
        for tab in ("graph", "forensics", "sql", "scorer", "benchmarks", "sar", "overview", "upload"):
            page.locator(f'[data-tab="{tab}"]').click()
            expect(page.locator(f"#view-{tab}")).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (width, tab)
        expect(page.locator("#run-analyze-btn")).to_be_disabled()
        if width == 1440:
            page.get_by_text("Try sample data", exact=True).click()
            try:
                expect(page.locator("#ds-badge")).to_have_text("Sample data", timeout=90000)
            except AssertionError:
                print(page.locator("#analyze-summary").text_content(), page.locator("#upload-status").text_content(), errors)
                raise
            expect(page.locator("#view-overview")).to_be_visible()
            page.locator("#import-action").click()
            page.get_by_text("Restore demo", exact=True).click()
            expect(page.locator("#run-analyze-btn")).to_be_disabled()
            expect(page.locator("#ds-badge")).to_have_text("Demo data")
        page.wait_for_load_state("networkidle")
        assert not errors, errors
        page.close()
    browser.close()
