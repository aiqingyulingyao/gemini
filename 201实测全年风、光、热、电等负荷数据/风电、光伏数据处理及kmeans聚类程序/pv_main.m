clc;clear all;
load gfsj;%全年数据进行据类分析
tc=[25 25 25 25 26 28 27 27 29 30 30 31 31 30 30 28 27 26 26 25*ones(1,5)];
for i=1:365
    for j=1:24
        ep(i,j)=abs(gfsj((i-1)*24+j))*50*(1-0.0035*(tc(j)-25))/1000;
        if ep(i,j)<=0.3
            ep(i,j)=0;
        end
        if j<=5 || j>=20
            ep(i,j)=0;
        end
    end
end
data=ep;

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

      %计算概率
      jishu=zeros(1,K);
      for i=1:365
          jishu(1,id(i))=jishu(1,id(i))+1;
      end
      gailv=jishu./sum(jishu);
figure;
x1=1:1:24;%y1=1:1:24;
for i=1:K
    y1=i*ones(1,24);
    plot3(x1,y1,center(i,:),'-*','Color',[rand(),rand(),rand()]);
    hold on
end
     xlabel('时段');

      ylabel('场景');

      zlabel('光伏发电功率');
      grid on;