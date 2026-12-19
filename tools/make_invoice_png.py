"""Draws testdata/invoice.png: an image-only invoice page for the file_facts vision check (run with Pillow)."""
import sys
from PIL import Image, ImageDraw, ImageFont

W, H = 1240, 1754
im = Image.new("RGB", (W, H), (250, 249, 245))
d = ImageDraw.Draw(im)
big, mid, small = (ImageFont.load_default(size=s) for s in (56, 30, 26))
d.text((90, 90), "Studio Lumen", font=big, fill=(30, 30, 30))
d.text((90, 165), "Fotografie & ontwerp  ·  Oudegracht 88, 3511 AV Utrecht  ·  KvK 81234567", font=small, fill=(90, 90, 90))
d.text((90, 300), "FACTUUR", font=big, fill=(30, 30, 30))
rows = [("Factuurnummer", "SL-2026-0419"), ("Factuurdatum", "28 november 2026"), ("Vervaldatum", "12 december 2026"),
        ("Aan", "Familie Jansen, Lindelaan 12, Utrecht")]
y = 400
for k, v in rows:
    d.text((90, y), k, font=mid, fill=(60, 60, 60)); d.text((420, y), v, font=mid, fill=(20, 20, 20)); y += 50
y += 60
d.line((90, y, W - 90, y), fill=(0, 0, 0), width=2); y += 20
for k, v in [("Gezinsfotoshoot, 2 uur op locatie", "€ 300,00"), ("Bewerking 20 foto's", "€ 71,90"),
             ("Reiskosten", "€ 0,00"), ("Subtotaal", "€ 371,90"), ("BTW 21%", "€ 78,10")]:
    d.text((90, y), k, font=mid, fill=(20, 20, 20)); d.text((W - 330, y), v, font=mid, fill=(20, 20, 20)); y += 55
d.line((90, y, W - 90, y), fill=(0, 0, 0), width=2); y += 25
d.text((90, y), "Totaal", font=big, fill=(0, 0, 0)); d.text((W - 400, y), "€ 450,00", font=big, fill=(0, 0, 0))
d.text((90, H - 200), "Graag binnen 14 dagen overmaken op NL44 RABO 0123 4567 89 o.v.v. het factuurnummer.", font=small, fill=(60, 60, 60))
im.save(sys.argv[1])
