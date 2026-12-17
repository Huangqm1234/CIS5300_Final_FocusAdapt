import pymupdf
from PIL import Image
from .common import *
def main():
    log=[]
    for path,qty in [(A/'figures',12),(A/'raw_results/phase4/figures',9)]:
        assert len(list(path.glob('*.pdf')))==qty
        for p in sorted(path.glob('*.pdf')):
            with pymupdf.open(p) as doc:
                assert len(doc)==1 and doc[0].get_text().strip()
                doc[0].get_pixmap(dpi=60)
            with Image.open(p.with_suffix('.png')) as im:
                size=im.size
                assert min(size)>360
                im.verify()
            assert p.with_suffix('.csv').stat().st_size>10
            if qty==12:assert p.with_suffix('.tex').exists()
            log.append(dict(figure=str(p.relative_to(A)),png_size=size,pdf_ok=True))
    with pymupdf.open(R/'layout_preview.pdf') as doc:
        assert len(doc)>=12
        for page in doc:
            page.get_pixmap(dpi=36)
            for block in page.get_text('blocks'):
                if block[4].strip()!=str(page.number+1):assert block[3]<730, (page.number+1,block)
                assert block[0]>0 and block[1]>0 and block[2]<=page.rect.width and block[3]<=page.rect.height,block
    for name in ['M4_METHOD.md','M4_METHOD.tex','APPENDIX_PROMPTS.tex','FINAL_REPORT_NOTES.tex','FINAL_RESULTS.md','START_HERE.md']:
        text=(A/name).read_text()
        assert not re.search(r'@[A-Z]+@',text)
        if name.endswith('.md'):
            for target in re.findall(r'\]\(([^)]+)\)',text):assert target=='SHA256SUMS' or (A/target).exists(),target
    assert len(list((A/'case_studies').glob('0*.md')))==6
    save(R/'figure_checks.json',dict(checked=log,verified=True))
    print('Verified figures:',len(log))
if __name__=='__main__':main()
