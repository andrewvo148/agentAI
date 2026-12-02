"""Render fake invoice PDFs plus labels.csv (the hand-checked answers) for invoice_agent.py.

The invoices are built to trip an extractor the way real ones do: two or more dates next to
each other, a "Bill To" address that isn't the biller's, deposits that make the total differ
from the amount due, and due dates given only as payment terms ("Net 30").
"""
import csv
import random
from datetime import date, timedelta
from pathlib import Path
from fpdf import FPDF

OUT_DIR = Path(__file__).parent / "invoices"
N_INVOICES = 15

# (name, street, city line, phone, email domain)
BILLERS = [
    ("TechFlow Solutions LLC", "890 Juniper Drive", "San Mateo, CA 94401", "(415) 555-7890", "techflowsol.com"),
    ("Brightline Electrical Inc.", "1427 Harbor Blvd", "Costa Mesa, CA 92627", "(714) 555-0142", "brightline-elec.com"),
    ("Cedar & Pine Landscaping", "56 Orchard Lane", "Boulder, CO 80302", "(303) 555-2210", "cedarpine.co"),
    ("Northwind Freight Co.", "3300 Industrial Pkwy", "Columbus, OH 43219", "(614) 555-9001", "northwindfreight.com"),
    ("Pixel Harbor Design Studio", "212 Water Street, Suite 4", "Portland, ME 04101", "(207) 555-3388", "pixelharbor.io"),
    ("Summit Office Supply", "7781 Commerce Way", "Denver, CO 80239", "(720) 555-6612", "summitoffice.com"),
    ("Greenleaf Catering Group", "19 Market Square", "Savannah, GA 31401", "(912) 555-4720", "greenleafcatering.com"),
    ("Atlas Network Services", "4500 Fiber Road, Bldg C", "Austin, TX 78744", "(512) 555-1186", "atlasnet.biz"),
    ("Ridgeway Legal Partners LLP", "100 Court Plaza, 12th Floor", "Hartford, CT 06103", "(860) 555-0400", "ridgewaylegal.com"),
    ("BlueCrest Plumbing", "88 Mill Pond Road", "Nashua, NH 03062", "(603) 555-7754", "bluecrestplumbing.com"),
    ("Quantum Ledger Accounting", "2150 Elm Avenue", "Madison, WI 53703", "(608) 555-2093", "quantumledger.net"),
    ("Silverline Print & Signs", "640 Grand River Ave", "Lansing, MI 48933", "(517) 555-8820", "silverlineprint.com"),
    ("Harbor Point Security", "9 Lighthouse Way", "Charleston, SC 29401", "(843) 555-6007", "harborpointsec.com"),
    ("Mesa Verde Cloud Hosting", "3901 Canyon Drive", "Tempe, AZ 85281", "(480) 555-3141", "mesaverdecloud.com"),
    ("Oakridge HVAC Services", "275 Furnace Street", "Knoxville, TN 37917", "(865) 555-9230", "oakridgehvac.com"),
]

# Customers are the "Bill To" party - their address is a distractor for biller_address.
CUSTOMERS = [
    ("Acme Retail Group", "500 Main Street", "Springfield, IL 62701"),
    ("Lakeside Medical Center", "1200 Shore Drive", "Erie, PA 16507"),
    ("Pioneer Robotics Ltd.", "77 Innovation Way", "Raleigh, NC 27606"),
    ("Granite State Bank", "15 Exchange Place", "Concord, NH 03301"),
    ("Willow Creek School District", "340 Schoolhouse Rd", "Ames, IA 50010"),
]

SERVICES = [
    ("Consulting - Systems Integration (hrs)", 150.00),
    ("Electrical panel upgrade", 1850.00),
    ("Monthly lawn maintenance", 240.00),
    ("Freight - LTL pallet", 315.50),
    ("Logo and brand guide", 2400.00),
    ("Copy paper, case of 10 reams", 52.99),
    ("Catering - lunch per guest", 24.75),
    ("Managed switch configuration", 95.00),
    ("Legal services (hrs)", 325.00),
    ("Water heater replacement", 1290.00),
    ("Quarterly bookkeeping", 780.00),
    ("Vinyl banner 3x8 ft", 89.00),
    ("Security guard shift (hrs)", 38.50),
    ("VPS hosting, 8 GB plan (months)", 64.00),
    ("Furnace inspection", 129.00),
]

DATE_FORMATS = [
    lambda d: d.strftime("%B %d, %Y").replace(" 0", " "),  # August 20, 2025
    lambda d: d.strftime("%m/%d/%Y"),                       # 08/20/2025
    lambda d: d.strftime("%d %b %Y").lstrip("0"),           # 20 Aug 2025
    lambda d: d.isoformat(),                                # 2025-08-20
]


def money(x):
    return f"${x:,.2f}"


def make_invoice(i, rng):
    name, street, city, phone, domain = BILLERS[i]
    cust = CUSTOMERS[i % len(CUSTOMERS)]
    fmt = DATE_FORMATS[i % len(DATE_FORMATS)]
    invoice_date = date(2025, 6, 2) + timedelta(days=rng.randint(0, 120))
    terms = rng.choice([15, 30, 45, 60])
    due_date = invoice_date + timedelta(days=terms)
    ship_date = invoice_date - timedelta(days=rng.randint(2, 10))

    desc, unit = SERVICES[i]
    qty = rng.randint(1, 40) if unit < 400 else rng.randint(1, 3)
    subtotal = round(qty * unit, 2)
    tax = round(subtotal * 0.0725, 2) if i % 2 else 0.0
    total = round(subtotal + tax, 2)
    deposit = round(total * 0.25, 2) if i % 4 == 3 else 0.0
    amount_due = round(total - deposit, 2)

    pdf = FPDF(format="letter")
    pdf.add_page()
    pdf.set_margins(20, 20)
    pdf.set_y(20)

    # Header: the biller. This is the address we want.
    pdf.set_font("Times", "B", 16)
    pdf.cell(0, 8, name, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Times", "", 10)
    for line in (street, city, f"Phone: {phone}", f"Email: billing@{domain}"):
        pdf.cell(0, 5, line, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    layout = i % 3
    if layout == 0:
        # Like the slide: due date and invoice date on one line.
        pdf.set_font("Times", "B", 10)
        pdf.cell(85, 7, f"Due Date: {fmt(due_date)}")
        pdf.cell(0, 7, f"Invoice Date: {fmt(invoice_date)}", align="R", new_x="LMARGIN", new_y="NEXT")
    elif layout == 1:
        # A small key/value table with several dates, due date not first.
        pdf.set_font("Times", "", 10)
        rows = [
            ("Invoice #", f"INV-{2025}{i + 1:03d}"),
            ("Invoice Date", fmt(invoice_date)),
            ("Ship Date", fmt(ship_date)),
            ("Payment Due", fmt(due_date)),
            ("Terms", f"Net {terms}"),
        ]
        for k, v in rows:
            pdf.set_x(120)
            pdf.cell(30, 5, k + ":")
            pdf.cell(0, 5, v, new_x="LMARGIN", new_y="NEXT")
    else:
        # Only payment terms: the due date has to be worked out.
        pdf.set_font("Times", "", 10)
        pdf.cell(0, 5, f"Invoice No. {domain[:3].upper()}-{i + 1:04d}", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 5, f"Date of Issue: {fmt(invoice_date)}", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 5, f"Payment Terms: Net {terms} days from date of issue", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    pdf.set_font("Times", "B", 10)
    pdf.cell(0, 5, "Bill To:", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Times", "", 10)
    for line in cust:
        pdf.cell(0, 5, line, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)

    pdf.set_font("Times", "B", 10)
    for text, w, align in (("Description", 90, "L"), ("Qty", 20, "R"), ("Unit Price", 30, "R"), ("Line Total", 30, "R")):
        pdf.cell(w, 7, text, border="B", align=align)
    pdf.ln()
    pdf.set_font("Times", "", 10)
    pdf.cell(90, 7, desc)
    pdf.cell(20, 7, str(qty), align="R")
    pdf.cell(30, 7, money(unit), align="R")
    pdf.cell(30, 7, money(subtotal), align="R", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    totals = [("Subtotal:", subtotal)]
    if tax:
        totals.append(("Sales Tax (7.25%):", tax))
    totals.append(("Total:", total))
    if deposit:
        totals += [("Less Deposit Received:", -deposit), ("Balance Due:", amount_due)]
    for label, value in totals:
        pdf.set_font("Times", "B" if label in ("Total:", "Balance Due:") else "", 10)
        pdf.set_x(110)
        pdf.cell(50, 6, label, align="R")
        pdf.cell(30, 6, money(value) if value >= 0 else f"-{money(-value)}", align="R", new_x="LMARGIN", new_y="NEXT")

    pdf.ln(8)
    pdf.set_font("Times", "I", 9)
    pdf.cell(0, 5, f"Please make checks payable to {name.rstrip('.')}. Thank you for your business!")

    file = f"invoice_{i + 1:02d}.pdf"
    pdf.output(str(OUT_DIR / file))
    return {
        "file": file,
        "biller": name,
        "biller_address": f"{street}, {city}",
        "amount_due": f"{amount_due:.2f}",
        "due_date": due_date.isoformat(),
    }


if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    rng = random.Random(42)  # same invoices every run
    labels = [make_invoice(i, rng) for i in range(N_INVOICES)]
    with open(OUT_DIR / "labels.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(labels[0]))
        writer.writeheader()
        writer.writerows(labels)
    print(f"Wrote {len(labels)} invoices and labels.csv to {OUT_DIR}")
