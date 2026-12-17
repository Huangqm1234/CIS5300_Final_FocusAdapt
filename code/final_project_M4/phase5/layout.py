from .common import *
import os,subprocess
def main():
    tmp=Path('/tmp/m4tex/full')
    tmp.mkdir(parents=True,exist_ok=True)
    sections=[r'\documentclass[11pt,twocolumn]{article}',r'\usepackage{amsmath,amssymb,graphicx,booktabs,url}',
              r'\setlength{\textwidth}{6.5in}',r'\setlength{\columnsep}{.25in}',r'\setlength{\textheight}{9in}',
              r'\setlength{\oddsidemargin}{0in}',r'\setlength{\topmargin}{-.55in}',r'\raggedbottom',
              r'\begin{document}',r'\input{M4_METHOD}',r'\input{FINAL_REPORT_NOTES}',r'\clearpage']
    for p in [*sorted(A.glob('*.tex')),*sorted((A/'tables').glob('*.tex')),*sorted((A/'figures').glob('*.tex')),*sorted((A/'figures').glob('*.pdf'))]:
        t=tmp/p.relative_to(A)
        t.parent.mkdir(exist_ok=True)
        shutil.copy2(p,t)
    for d,count in [('tables',6),('figures',12)]:
        pages=sorted((A/d).glob('*.tex'))
        assert len(pages)==count
        for i,p in enumerate(pages):
            sections.append(r'\input{'+str(p.relative_to(A))+'}')
            if d=='tables' or i%2==1:sections.append(r'\clearpage')
    sections.extend([r'\appendix',r'\input{APPENDIX_PROMPTS}',r'\end{document}'])
    file=tmp/'check_layout.tex'
    file.write_text('\n'.join(sections)+'\n')
    shutil.copy2(file,R/file.name)
    subprocess.run(['/tmp/m4tex/tectonic','-C','--keep-logs',file.name],cwd=tmp,
                   env=dict(os.environ,XDG_CACHE_HOME='/tmp/m4tex/cache'),check=True)
    log=file.with_suffix('.log').read_text()
    assert not any(s in log for s in ['Missing character','Undefined control sequence','Overfull']),log[-500:]
    shutil.copy2(file.with_suffix('.pdf'),R/'layout_preview.pdf')
    meta=dict(compiled=True,engine='Tectonic 0.15, offline cache',template='two-column article layout proof',
              pdf=sha(R/'layout_preview.pdf'),overfull=False)
    save(R/'latex_check.json',meta)
if __name__=='__main__':main()
