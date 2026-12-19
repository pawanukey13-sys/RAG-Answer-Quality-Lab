# from pathlib import Path
# import pymupdf
# def extract_txt_from_pdf(Pdf_path):
#     """
#     Extract text from a pdf, page by page.
#     Return a list of disctionary conatning text and metadata.
#     """
#     Pdf_path = Path(Pdf_path)
#     if not Pdf_path.exists():
#         raise FileNotFoundError(f"pdf not found {Pdf_path}")
#     if Pdf_path.suffix.lower() != ".pdf":
#         raise ValueError("File should be in pdf formate")
#     extracted_pages = []
    
#     with pymupdf.open(Pdf_path) as pdf:
#         for page_number,page in enumerate(pdf,start=1):
#             text = page.get_text("text").strip()
#             if text:
#                 extracted_pages.append({
#                     "text":text,
#                     "page":page_number,
#                     "source":Pdf_path.name
#                 })
#     return extracted_pages    

# if __name__ == "__main__":
#     pdf_file = Path("data/raw/pawankumarukey_resume.pdf")
#     pages = extract_txt_from_pdf(pdf_file)
#     print(f"Total page contaning text:{len(pages)}")
    
#     for page in pages:
#          print(f"\n--- Page {page['page']} ---")
#          print(page["text"])

from pathlib import Path
import pymupdf
def extract_txt_from_pdf(Pdf_path):
    """
    Extract text from a pdf, page by page.
    Return a list of disctionary conatning text and metadata.
    """
    Pdf_path = Path(Pdf_path)
    if not Pdf_path.exists():
        raise FileNotFoundError(f"pdf not found {Pdf_path}")
    if Pdf_path.suffix.lower() != ".pdf":
        raise ValueError("File should be in pdf formate")
    extracted_pages = []
    
    with pymupdf.open(Pdf_path) as pdf:
        for page_number,page in enumerate(pdf,start=1):
            text = page.get_text("text").strip()
            if text:
                extracted_pages.append({
                    "text":text,
                    "page":page_number,
                    "source":Pdf_path.name
                })
    return extracted_pages    

if __name__ == "__main__":
    pdf_file = Path("data/raw/pawankumarukey_resume.pdf")
    pages = extract_txt_from_pdf(pdf_file)
    print(f"Total page contaning text:{len(pages)}")
    
    for page in pages:
         print(f"\n--- Page {page['page']} ---")
         print(page["text"])