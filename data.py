import easyocr

reader = easyocr.Reader(['en'])
data = reader.readtext('research_paper.pdf')
