"""Generate the short Vietnamese review using ReportLab and the recorded CSVs."""
from pathlib import Path
from csv import DictReader
import json
from statistics import mean
from reportlab.lib.colors import HexColor as C
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'output'/'pdf'
OUT.mkdir(exist_ok=True,parents=True)
def read(f,folder='prophet_audit'):
    with (ROOT/'runs'/folder/(f+'.csv')).open(encoding='utf8',newline='') as file:
        return list(DictReader(file))
def num(n,d=2):
    return f'{float(n):.{d}f}'.replace('.',',').replace('-','−')
def sign(x):
    return ('+' if float(x)>0 else '')+num(x)
def interval(r):
    return '['+num(r['lo95'])+' … '+num(r['hi95'])+']'
for k,file in [('Body','calibri'),('Bold','calibrib'),('Title','cambriab')]:
    fonts.registerFont(TTFont(k,'C:/Windows/Fonts/'+file+'.ttf'))
fonts.registerFontFamily('Body',normal='Body',bold='Bold')
W,H=A4
X=45
L=W-2*X
ink=C('#182f41')
teal=C('#00665d')
muted=C('#476572')
soft=C('#eaf5f2')
hair=C('#c8dcd9')
orange=C('#9b431f')
c=Canvas(str(OUT/'INTACT-Prophet.pdf'),pagesize=A4)
c.setTitle('INTACT–Prophet | Phiếu bầu, thời điểm và tác động')
c.setAuthor('SSCO · Ghi chép thực nghiệm')

def label(x,y,text,font='Body',size=11,col=ink,right=False):
    c.setFillColor(col)
    c.setFont(font,size)
    (c.drawRightString if right else c.drawString)(x,y,text)
def line(y):
    c.setStrokeColor(hair)
    c.setLineWidth(.65)
    c.line(X,y,W-X,y)
def page(i,tag,title):
    global y
    if i>1:
        end()
    label(X,H-36,'SSCO    /    ADAPTIVE INFLUENCE MAXIMIZATION','Bold',9,teal)
    label(W-X,H-36,tag,'Bold',9,teal,True)
    line(H-44)
    label(X,H-82,title,'Title',21,ink)
    label(X,27,'INTACT–Prophet     /     Kiểm tra thực nghiệm','Body',9,muted)
    label(W-X,27,f'{i:02d}    /    03','Bold',9,teal,True)
    line(42)
    y=H-98
def end():
    print('bottom',round(y,1))
    assert y>42
    c.showPage()
def para(txt,small=False,note=False):
    global y
    size,lead=(10.2,13) if small else (11.7,15.3)
    s=ParagraphStyle('s',fontName='Body',fontSize=size,leading=lead,textColor=muted if small else ink)
    p=Paragraph(txt,s)
    pad=11 if note else 0
    _,h=p.wrap(L-2*pad,500)
    if note:
        c.setFillColor(soft)
        c.rect(X,y-h-2*pad,L,h+2*pad,stroke=0,fill=1)
        c.setFillColor(teal)
        c.rect(X,y-h-2*pad,2.5,h+2*pad,stroke=0,fill=1)
    p.drawOn(c,X+pad,y-h-pad)
    y-=h+2*pad+8
def heading(t):
    global y
    y-=16
    label(X,y,t,'Bold',14.2,teal)
    y-=8
def table(widths,rows,hi=(),h=23,fs=10.8):
    global y
    widths=[w*L/sum(widths) for w in widths]
    for i,row in enumerate(rows):
        c.setFillColor(C('#dbece9') if not i else soft if i in hi else C('#f4f7f8') if i%2==0 else C('#ffffff'))
        c.rect(X,y-h,L,h,fill=1,stroke=0)
        left=X
        for j,(w,v) in enumerate(zip(widths,row)):
            f='Bold' if i in hi or not i else 'Body'
            assert fonts.stringWidth(v,f,fs) <= w-10,(v,w)
            label(left+6 if not j else left+w-6,y-h/2-fs*.32,v,f,fs,teal if i in hi else ink,bool(j))
            left+=w
        y-=h
        line(y)
    y-=9

means={r['model']:r for r in read('means') if r['bank']=='fresh500'}
deltas={r['right']:r for r in read('paired') if r['bank']=='fresh500' and r['left']=='adaptive'}
gain=read('gain_episodes')
gd={r['right']:r for r in read('gain_paired')}
page(1,'01    /    HIỆU QUẢ 10 NGÀY','Phiếu bầu có giúp chọn thời điểm gieo seed?')
para('<b>Ý tưởng tự nhiên.</b> Nếu trong nhiều tương lai khác nhau ta vẫn muốn chọn cùng một người, có lẽ nên mời họ ngay. Với người chỉ hữu ích trong một vài tương lai, ta có thể chờ thêm thông tin. Câu hỏi là số người được đồng thuận có phản ánh giá trị của việc hành động sớm hay không.',note=True)
heading('Tách hai quyết định')
para('Ở mỗi ngày, Prophet lấy 64 mẫu cạnh truyền thành công cho phần đồ thị còn có thể lan truyền. Trong mỗi mẫu, greedy chọn một tập seed với toàn bộ ngân sách còn lại. Tần suất xuất hiện của node v trong 64 tập là c(v). Biến thể medoid giữ tập gần vector tần suất nhất theo khoảng cách L1. Nó đếm số node trong tập này có c(v) ≥ 0,3 − 0,2t/9, với t từ 0 đến 8. Ngày cuối chi hết ngân sách.')
para('Trong bản lai, số đếm trên quyết định <b>chi bao nhiêu</b>. SAA quyết định <b>chọn ai</b> bằng cách thêm từng node cho độ phủ tăng thêm trung bình lớn nhất trên 64 mẫu độc lập. Điểm được cập nhật sau mỗi lựa chọn để tính phần trùng lặp.')
para('<b>Đối chiếu bộ chạy cũ.</b> Trên 500 node, medoid chọn cả lịch và node đạt 280,51. Dùng lại cơ chế lập lịch nhưng giao phần chọn node cho SAA đạt 295,49. Chia đều với SAA 64 đạt 292,38. Trên 200 node, bản lai 16 mẫu đạt 98,96 so với 99,43 của SAA chia hai đợt và 83,53 của WS-option. Các số này thuộc hai cấu hình khác nhau.',small=True)
heading('Thử nghiệm mới trên 100 đồ thị')
rows=[['Lịch và bộ chọn','Số mẫu / đợt','Độ phủ','Δ của Prophet','Khoảng 95%']]
for key,name in [('adaptive','Prophet + SAA 64'),('swapped','Đổi lịch + SAA 64'),('fixed64','Lịch cố định + SAA 64'),('equal64','Chia đều + SAA 64'),('equal128','Chia đều + SAA 128')]:
    r=means[key]
    d=deltas.get(key)
    rows.append([name,num(r['samples'],1),num(r['mean']),sign(d['delta']) if d else '—',interval(d) if d else '—'])
table([164,85,69,88,99],rows,[1],h=23,fs=10.6)
para('Độ phủ là số node đã được kích hoạt sau 10 ngày, tính cả 50 seed. Δ lấy Prophet trừ từng đối chứng. Số mẫu cộng cả bỏ phiếu và chọn node trong một đợt 10 ngày. Chi phí xử lý mỗi mẫu có thể khác nhau.',small=True)
para('<b>Đổi lịch</b> ghép 100 đồ thị thành 50 cặp. Mỗi đồ thị nhận dãy ngân sách của đồ thị cùng cặp và vẫn chọn node theo trạng thái của chính nó. <b>Lịch cố định</b> dùng dãy 5, 6, 6, 7, 7, 5, 5, 3, 3, 3 xây từ bộ chạy cũ. <b>Chia đều</b> dùng 5 seed mỗi ngày.')
para('<b>Kết luận.</b> Lợi thế 3,11 node của Prophet + SAA so với chia đều SAA 64 trên bộ chạy cũ giảm còn 0,89 node. Chưa có bằng chứng rõ rằng việc ghép lịch đúng với trạng thái tạo ra lợi ích. Khoảng ước lượng vẫn cho phép cả tác động dương và âm.',note=True)
para('ER có hướng với 500 node, xác suất cạnh 0,01. Mỗi cạnh vào v truyền độc lập với xác suất 1/bậc vào của v. Seed đồ thị 750000–750099, seed môi trường 850000–850099. Các chính sách dùng chung số ngẫu nhiên theo cạnh và ngày. Bootstrap 10.000 lần theo 50 cặp, chưa hiệu chỉnh nhiều so sánh.',small=True)

page(2,'02    /    KIỂM TRA CƠ CHẾ','Khi chỉ đổi tên node, lịch có đổi theo?')
para('<b>Giữ nguyên thế giới mô phỏng.</b> Với mỗi đồ thị, giữ nguyên 64 kịch bản ngày đầu và mọi tập node mà mỗi ứng viên có thể tiếp cận. Chỉ đổi thứ tự ID đưa vào greedy, rồi ánh xạ kết quả về ID ban đầu. Đo riêng tập do Prophet đề xuất và ngân sách là kích thước của tập đó.',note=True)
heading('Phiếu bầu nhạy với quy tắc phá hòa')
para('Trong greedy_cover, hàng đợi dùng cặp (−gain, ID). Nhiều node có cùng số người tiếp cận. Một node có thể được chọn lặp lại vì thứ tự ID ấy được giữ qua mọi kịch bản. Chọn tập medoid và áp ngưỡng khuếch đại ảnh hưởng của những quyết định này.')
ties=read('ties')
order=read('order')
def avg(rs,k):
    return mean(float(r[k]) for r in rs)
def count(rs,k):
    return str(sum(int(r[k]) for r in rs))+'/100'
table([194,85,85,85],[
['Thay đổi ở ngày đầu','Đổi số seed','Đổi tập','Jaccard'],
['Đảo thứ tự ID',count(ties,'changed_budget'),count(ties,'changed_set'),num(avg(ties,'vote_jaccard'),3)],
['Hoán vị ID ngẫu nhiên',count(order,'raw_changed'),count(order,'raw_set_change'),num(avg(order,'raw_jaccard'),3)],
['Hoán vị sau khi sửa phá hòa',count(order,'gain_changed'),count(order,'gain_set_change'),num(avg(order,'gain_jaccard'),3)]],[3])
para('Jaccard là kích thước giao chia cho kích thước hợp giữa hai tập. Mỗi đồ thị dùng một hoán vị ngẫu nhiên. Khi giữ số seed và đảo ID, SAA đạt Jaccard 0,996. Bảng đo đề xuất của Prophet trước khi SAA chọn lại node.',small=True)
heading('Đổi quy tắc phá hòa làm thay đổi cả ngân sách')
para('Thử sắp ứng viên theo độ phủ tăng thêm trung bình khi gieo từng node riêng lẻ, sau đó dùng dãy độ phủ theo kịch bản nếu trung bình bằng nhau. Greedy vẫn ưu tiên độ phủ biên trong từng kịch bản. Nếu hai dãy trùng hoàn toàn thì vẫn có thể phụ thuộc ID. Kết quả 0/100 chỉ mô tả phép kiểm tra này.')
para('Ngân sách trung bình ngày đầu tăng từ 5,39 lên 7,86. Khi giữ nguyên ngưỡng và chạy lại đủ 10 ngày, bản sửa đạt <b>'+num(avg(gain,'spread'))+'</b> node. Chênh lệch so với bản gốc là '+sign(gd['adaptive']['delta'])+' node, khoảng 95% '+interval(gd['adaptive'])+'. Đây là kiểm tra thăm dò trên cùng bộ đồ thị. Cần hiệu chỉnh lại ngưỡng trên tập validation riêng trước khi đánh giá tiếp.')
def series(records):
    return [mean(day) for day in zip(*(json.loads(r['schedule']) for r in records))]
before=series([r for r in read('episodes') if r['model']=='adaptive'])
after=series(gain)
label(X,y-6,'Số seed trung bình mỗi ngày','Bold',10.4,ink)
label(X+239,y-6,'■  Bản gốc','Bold',10,teal)
label(X+332,y-6,'■  Phá hòa theo độ phủ','Bold',10,orange)
for t,(a,b) in enumerate(zip(before,after)):
    x=X+L*(t+.5)/10
    for x0,val,col in [(x-12,a,teal),(x+1,b,orange)]:
        c.setFillColor(col)
        c.rect(x0,y-61,11,4*val,stroke=0,fill=1)
        label(x0-1,y-57-0+4*val,num(val,1),'Body',8,col)
    label(x-3,y-73,str(t+1),'Body',9,muted)
line(y-61)
y-=84
heading('Vì sao nên để SAA chọn node?')
para('Với ngân sách đúng bằng đề xuất ngày đầu của Prophet gốc, đo độ phủ sau 10 ngày nếu không gieo thêm. Trên 128 kịch bản độc lập dùng để chấm mỗi đồ thị, tập do Prophet đề xuất đạt <b>76,86</b> node và tập do SAA chọn đạt <b>97,95</b>. Chênh lệch 21,09 node có khoảng bootstrap 95% từ 19,17 đến 23,02.')
para('<b>Giới hạn diễn giải.</b> Đây là phép thử chỉ gieo một lần. Ở bài toán nhiều ngày, độ phủ cuối còn phụ thuộc những cơ hội gieo tiếp. Tần suất có mặt trong nghiệm khi biết trước tương lai không đo trực tiếp cái giá của việc chờ thêm một ngày.',note=True)

page(3,'03    /    DIRECT INTACT','Nên học tác động nào cần đạt ngay?')
para('<b>Tình huống.</b> Hai người cùng tiếp cận một nhóm độc giả. Mỗi người có thể chỉ được chọn trong một nửa số kịch bản dù nhóm ấy luôn cần được tiếp cận. Ngược lại, một người thường xuyên xuất hiện trong nghiệm nhưng mời vào ngày mai vẫn kịp. Hai trường hợp đặt ra hai câu hỏi khác nhau về sự thay thế và thời điểm.',note=True)
heading('Ba mô hình đang trả lời ba câu hỏi')
para('<b>Prophet</b> đếm số lần một node có mặt trong tập greedy dùng hết ngân sách còn lại nếu biết trước các cạnh thành công. Dòng “prophet” trong bảng cũ nhìn thấy cạnh thật, chỉ là mốc tham khảo có thông tin tương lai. Greedy không bảo đảm đạt tối ưu.')
para('<b>ValueGNN</b> dùng trạng thái, các node vừa chọn, cấu trúc đồ thị, thời gian và ngân sách để hồi quy độ phủ biên từng node bằng MSE. Log có 50.133 trạng thái train và 2.378 trạng thái validation. Tỷ lệ giá trị top-1 đạt 0,929 ở epoch 0. Chưa có checkpoint hoặc kết quả chạy đủ 10 ngày trong thư mục đã kiểm tra.')
para('<b>Direct INTACT</b> nhận ngân sách và bốn ngưỡng tác động. Sau mỗi lựa chọn, nó trừ hiệu ứng kỳ vọng của tập đã chọn khỏi mục tiêu và cập nhật phần trùng lặp. Trong mục 3.7, mỗi trạng thái có hai yêu cầu khả thi nhưng không có nghiệm chung. Một lượt chỉ thành công khi giải đúng cả hai sau khi cấm cặp tham chiếu.')
summ={(r['group'],r['model']):float(r['rate']) for r in read('summary','direct_ar') if r['file']=='predictions'}
rows=[['Bộ chọn trong mục 3.7','Gốc A','Gốc B','Mới A','Mới B']]
for key,name in [('direct','Direct Top-K'),('critic_pool','Critic bốn hiệu ứng'),('ar','Direct tuần tự'),('no_residual','Bỏ cập nhật mục tiêu thực'),('rule','Quy tắc không học')]:
    rows.append([name]+[num(100*summ[g+'/ban/'+mode,key],1)+'%' for g in ['pilot','fresh'] for mode in ['priority','cross']])
table([201,76,76,76,76],rows,[3],h=21.5)
para('A đối chiếu độ phủ thường ngày 1 và độ phủ có trọng số đến ngày 2. B đảo hai cách tính trọng số. Gốc A/B có 99/83 trạng thái, mới A/B có 89/79. Mô hình học lấy trung bình ba seed huấn luyện. Quy tắc dùng cùng đặc trưng lan truyền, ưu tiên biên nhỏ nhất. Các tỷ lệ này không đo độ phủ cả chiến dịch.',small=True)
para('<b>Giới hạn của Direct.</b> Mô hình chỉ học với hai seed. Trên 53 đồ thị 32 node có hai yêu cầu xung đột loại A khi dùng bốn seed, tỷ lệ giải đúng cả hai còn 57,2%, so với 75,5% cho quy tắc không học. Khả năng chuyển sang ngân sách lớn và lợi ích của phần học vẫn cần kiểm tra.')
heading('Thử nghiệm tiếp theo đề xuất')
para('Giữ cùng đồ thị và cùng kịch bản, so hai nhánh gieo thêm một seed hôm nay hoặc giữ lại để dùng ngày mai. Cả hai nhánh có cùng tổng ngân sách và cùng chính sách tiếp diễn chỉ thấy lịch sử đã quan sát. Chênh lệch độ phủ cuối là nhãn cho giá trị gieo sớm. Dùng SAA làm bộ chọn chung để kiểm tra riêng lịch chi.')
para('Sau đó mới thay bộ chọn bằng Direct và truyền mục tiêu tác động thay cho danh tính node. Cần giữ hai đối chứng là SAA cùng chi phí mô phỏng và quy tắc không học. Đây là đề xuất cho vòng nghiên cứu sau.',small=True)
end()
c.save()

