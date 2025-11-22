import fitz

print("Loading PDF...")

pdf_path = "data/AeroMax_Pro_Drone_X7_Technical_Manual.pdf"

doc = fitz.open(pdf_path)

print("Total Pages:", len(doc))

page1_text = doc.load_page(0).get_text("text")
print("\nSample text from page 1:\n")
print(page1_text[:800])
