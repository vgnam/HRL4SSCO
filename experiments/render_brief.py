from pathlib import Path
import fitz, re
root=Path(__file__).parent
md=(root/'INTACT-SSCO.md').read_text(encoding='utf8')
doc=fitz.open()
ink=(.075,.155,.23)
muted=(.29,.36,.41)
teal=(.0,.385,.36)
light=(.91,.96,.95)
fonts={k:fitz.Font(fontfile='C:/Windows/Fonts/'+f+'.ttf') for k,f in [('Reg','calibri'),('Bold','calibrib')]}
def write(x,y,s,sz=11,font='Reg',color=ink):
    page.insert_text((x,y),s,fontname=font,fontsize=sz,color=color)
def wrap(s,sz,font,width):
    lines=[]
    for word in s.split():
        if lines and fonts[font].text_length(lines[-1]+' '+word,fontsize=sz)<=width:lines[-1]+=' '+word
        else:lines.append(word)
    return lines
def block(s,y,sz,font='Reg',color=ink,pad=0):
    lines=wrap(s,sz,font,501-pad*2)
    h=sz*1.25
    if pad:
        page.draw_rect((47,y,548,y+h*len(lines)+pad*1.6),color=None,fill=light)
        page.draw_rect((47,y,50,y+h*len(lines)+pad*1.6),color=None,fill=teal)
    for i,line in enumerate(lines):write(47+pad,y+pad*.8+sz+i*h,line,sz,font,color)
    return y+len(lines)*h+pad*1.6+8
for num,sect in enumerate(md.split('\n---\n'),1):
    parts=sect.strip().split('\n\n')
    title,sub=parts[0].splitlines()
    for scale in (1,.98,.96,.94,.92,.90,.88,.86):
        page=doc.new_page(width=595,height=842)
        for name,f in fonts.items():page.insert_font(fontname=name,fontbuffer=f.buffer)
        write(47,43,'INTACT    /    SSCO                                         NGHIÊN CỨU THĂM DÒ',9.5,'Bold',teal)
        write(488,43,'AIM   •   200',9.5,'Bold',muted)
        page.draw_line((47,54),(548,54),color=teal,width=1.1)
        write(47,79,sub[3:],10.5,'Bold',teal)
        write(47,109,title[2:],25,'Bold')
        y=122
        for p in parts[1:]:
            if p.startswith('### '):
                y=block(p[4:],y+3,14*scale,'Bold',teal)-4
            elif p.startswith('> '):
                y=block(p[2:],y,14*scale,'Bold',ink,12)
            elif p.startswith('|'):
                for i,line in enumerate(p.splitlines()):
                    if '---' in line:continue
                    row=[x.strip() for x in line.strip('|').split('|')]
                    bg=ink if not i else (light if i%2==0 else (.975,.98,.98))
                    h=20.5*scale
                    page.draw_rect((47,y,548,y+h),color=None,fill=bg)
                    xx=[56,245,341,441] if num!=3 else [56,251,352,454]
                    for j,c in enumerate(row):
                        size=10.5*scale
                        face='Bold' if not i or not j else 'Reg'
                        assert fonts[face].text_length(c,fontsize=size)<(xx+[552])[j+1]-xx[j],c
                        write(xx[j],y+14*scale,c,size,face,(1,1,1) if not i else ink)
                    y+=h
                y+=9
            else:y=block(p,y,12.1*scale)
        if y<=788:break
        doc.delete_page(-1)
    assert y<=788,(num,y)
    print(num,scale,y)
    page.draw_line((47,798),(548,798),color=(.75,.82,.82),width=.7)
    write(47,816,'Adaptive Influence Maximization     /     10 ngày, 10 seed',9,'Reg',muted)
    write(510,816,f'0{num} / 04',9,'Bold',teal)
    for arx in ['2502.05537','2607.26056','2605.17058']:
        for rect in page.search_for(arx):
            page.insert_link({'kind':fitz.LINK_URI,'from':rect,'uri':'https://arxiv.org/abs/'+arx})
doc.subset_fonts()
doc.save(root/'INTACT-SSCO.pdf',garbage=4,deflate=True)
doc.close()
with fitz.open(root/'INTACT-SSCO.pdf') as d:
    assert len(d)==4
    for i,p in enumerate(d):
        assert 'ngày' in p.get_text() and '\ufffd' not in p.get_text()
        p.get_pixmap(matrix=fitz.Matrix(.86,.86)).save(root/'runs'/f'page{i+1}.png')
