%本程序用来对数据做预处理
%fs = xlsread('全年风速小时级数据','sheet1', 'B2:B8761');
clc;clear all;
load tt;
fs=tt;
vrate=14;vcutin=3.5;vcutoff=27;prate=10;d=prate/vrate^3;
for i=1:8760
    if (fs(i)<=vcutin) || (fs(i)>=vcutoff) 
    Pwind(i)=0;
elseif fs(i)>vcutin && fs(i)<=vrate 
    Pwind(i) = d*fs(i)^3;
elseif fs(i)>vrate || fs(i)<=vcutoff 
    Pwind(i) = prate;
    end
end
for i=1:365
    for j=1:24
        pwind(i,j)=Pwind(24*(i-1)+j);
    end
end
data=pwind;

[m,n]=size(data); %求输入数据点的个数m
id=zeros(m,1);
K=10;
%随机初始化聚类中心
C=zeros(K,n);
for i=1:K
    C(i,:)=data(randi(m,1),:);     %随机初始化聚类中心%randi(n,1)产生一个1到n的伪随机整数
end
%C(i)表示第i类的聚类中心
 for i=1:100
%while 1
    %分配簇
    for x=1:m
        for y=1:K
            d(y)=norm(data(x,:)-C(y,:)); %计算数据点到每个聚类中心的距离
        end
        [~,idx]=min(d);
        id(x)=idx;
    end
    %更新聚类中心 
    new_C=zeros(K,n);
    num=zeros(K);
    q=0;
    for y=1:K
        for x=1:m
            if id(x,1)==y
            new_C(y,:)=new_C(y,:)+data(x,:);
            num(y)=num(y)+1;
            end
        end
        new_C(y,:)=new_C(y,:)/num(y);
        if norm(new_C(y,:)-C(y,:))<0.1  %判断是否收敛
            q=q+1;
        end
    end
% %更新聚类第二种写法
%     for y=1:K
%         datak=data(id==y,:);  %属于第k类的数据点
%         new_C(y,:)=mean(datak);
%         if norm(new_C(y,:)-C(y,:))<0.1
%             q=q+1;
%         end
%     end
%%%
    if q==K
        break;
    else
        C=new_C;
    end
end
center=C;
figure
%[id,center]=k_means(data,K);
for i=1:K
loglog(data(id==i,1),data(id==i,24),'*','Color',[rand(),rand(),rand()]);
hold on;
end

plot(center(:,1),center(:,24),'ro');
grid on;
figure;
x1=1:1:24;%y1=1:1:24;
for i=1:K
    y1=i*ones(1,24);
    plot3(x1,y1,center(i,:),'-*','Color',[rand(),rand(),rand()]);
    hold on
end
     xlabel('时段');

      ylabel('场景');

      zlabel('风力发电功率');
      grid on;
      %计算概率
      jishu=zeros(1,K);
      for i=1:365
          jishu(1,id(i))=jishu(1,id(i))+1;
      end
      gailv=jishu./sum(jishu);
