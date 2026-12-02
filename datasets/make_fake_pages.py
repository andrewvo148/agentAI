"""Render fake document pages (PNG) for testing entities.py."""
import textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).parent / "sample_pages"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
WIDTH, HEIGHT = 1240, 1754  # A4 at 150 dpi
MARGIN = 100


def font(size, bold=False):
    name = "DejaVuSerif-Bold.ttf" if bold else "DejaVuSerif.ttf"
    try:
        return ImageFont.truetype(str(FONT_DIR / name), size)
    except OSError:
        return ImageFont.load_default(size)


PAGES = [
    (
        "HOGWARTS SCHOOL of WITCHCRAFT and WIZARDRY",
        """Headmaster: Albus Dumbledore
Order of Merlin, First Class

Mr H. Potter
The Cupboard under the Stairs
4 Privet Drive, Little Whinging, Surrey

31 July 1991

Dear Mr Potter,

We are pleased to inform you that you have been accepted at Hogwarts School of Witchcraft and Wizardry. Please find enclosed a list of all necessary books and equipment.

Term begins on 1 September 1991. The Hogwarts Express departs from Platform Nine and Three-Quarters, King's Cross Station, London, at 11 o'clock.

We await your owl by no later than 31 July.

Yours sincerely,

Minerva McGonagall
Deputy Headmistress""",
    ),
    (
        "GRINGOTTS WIZARDING BANK — RECEIPT",
        """Branch: Diagon Alley, London
Receipt No. GWB-1991-0713
Date: 31 July 1991

Account holder: Harry James Potter
Vault: 687
Accompanied by: Rubeus Hagrid, Keeper of Keys and Grounds, Hogwarts
Served by: Griphook (goblin)

Withdrawal:
  Gold Galleons ........................ 50
  Silver Sickles ...................... 120
  Bronze Knuts ......................... 300

Purchases noted on this visit:
  Ollivanders — wand, holly, 11 inches .......... 7 Galleons
  Madam Malkin's Robes for All Occasions ........ 12 Galleons
  Flourish and Blotts — set books ............... 9 Galleons
  Eeylops Owl Emporium — snowy owl (Hedwig) ..... 10 Galleons

Separate transaction: Vault 713 — one small package removed
on the authority of Albus Dumbledore.

Fraud upon Gringotts is punishable by law.""",
    ),
    (
        "THE DAILY PROPHET",
        """Friday 2 May 1998 — Special Edition — 5 Knuts

YOU-KNOW-WHO DEFEATED AT HOGWARTS
by Rita Skeeter

HOGSMEADE, SCOTLAND — In the early hours of this morning, the Dark Lord, born Tom Marvolo Riddle, was defeated in the Great Hall of Hogwarts School of Witchcraft and Wizardry by Harry Potter, 17.

Witnesses including Neville Longbottom and Ginny Weasley described a battle lasting through the night between Death Eaters and defenders from the Order of the Phoenix and Dumbledore's Army.

Kingsley Shacklebolt has been named acting Minister for Magic. Speaking at the Ministry of Magic in Whitehall, London, he announced that Azkaban will no longer be guarded by Dementors.

Among the fallen are Remus Lupin, Nymphadora Tonks, Fred Weasley and Severus Snape.

Hermione Granger and Ronald Weasley declined to comment.

Continued on page 4.""",
    ),
]


def render(title, body):
    img = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(img)
    y = MARGIN
    size = 40  # shrink long titles until they fit between the margins
    while draw.textlength(title, font=font(size, bold=True)) > WIDTH - 2 * MARGIN:
        size -= 2
    draw.text((MARGIN, y), title, font=font(size, bold=True), fill="black")
    y += 80
    draw.line((MARGIN, y, WIDTH - MARGIN, y), fill="black", width=3)
    y += 40
    body_font = font(26)
    for paragraph in body.split("\n"):
        lines = textwrap.wrap(paragraph, width=66, replace_whitespace=False) or [""]
        for line in lines:
            draw.text((MARGIN, y), line, font=body_font, fill="black")
            y += 38
    return img


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for n, (title, body) in enumerate(PAGES, start=1):
        path = OUT_DIR / f"page_{n}.png"
        render(title, body).save(path)
        print(path)
