"""Script to create a test PDF file.

Note: This script requires reportlab. Install with: pip install reportlab
Alternatively, use any PDF creation tool or existing PDF files for testing.
"""

import sys

def create_test_pdf(output_path: str):
    """Create a simple test PDF with text."""
    try:
        from reportlab.pdfgen import canvas
        from reportlab.lib.pagesizes import letter
    except ImportError:
        print("Error: reportlab not installed. Install with: pip install reportlab")
        print("Alternatively, use an existing PDF file for testing.")
        sys.exit(1)
    
    c = canvas.Canvas(output_path, pagesize=letter)
    width, height = letter
    
    # Add text
    c.drawString(100, height - 100, "Test PDF Document")
    c.drawString(100, height - 150, "This is a test PDF file for unistruct.")
    c.drawString(100, height - 200, "It contains extractable text.")
    c.drawString(100, height - 250, "Email: test@example.com")
    c.drawString(100, height - 300, "URL: https://example.com")
    
    c.save()
    print(f"Created test PDF: {output_path}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        output_path = sys.argv[1]
    else:
        output_path = "test.pdf"
    create_test_pdf(output_path)

