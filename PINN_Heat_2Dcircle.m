clc; clear;

%% parameter
D = 0.15;     % 热传导系数
L = 1.0;     % 空间尺寸
Tmax = 1.0;  % 模拟时长

%% 划分初始网格
model = createpde;
geometryFromEdges(model,@circleg);

% figure 
% pdegplot(model,EdgeLabels="on"); 
% axis equal

applyBoundaryCondition(model,"dirichlet", ...
    Edge=1:model.Geometry.NumEdges,u=20);



msh = generateMesh(model,Hmax=0.05,Hgrad=2, ...
    Hedge={1:model.Geometry.NumEdges,0.005});
% figure 
% pdemesh(model); 
% axis equal

boundaryNodes = findNodes(msh,"region", ...
                          Edge=1:model.Geometry.NumEdges);
domainNodes = setdiff(1:size(msh.Nodes,2),boundaryNodes);

domainCollocationPoints = msh.Nodes(:,domainNodes)';

x_c = domainCollocationPoints(:,1);
y_c = domainCollocationPoints(:,2);
t_c = Tmax*rand(length(x_c),1);
%% 生成训练数据
% 定义计算区域 [0,1]x[0,1]
xMin =0; xMax =1;
yMin =0; yMax =2;

% 1. 边界条件点

N0 = 1000;
x0 = x_c(1:8:end,1);
y0 = y_c(1:8:end,1);
t0 = zeros(length(x0),1);
C0 = 25*ones(length(x0),1);  % 初始條件

xMin =0; xMax =1;
yMin =0; yMax =1;
numBCPoints =1600; % 边界条件点数
% 1. 边界条件点
domainBoundaryPoints =msh.Nodes(:,domainNodes)';
xBC = domainBoundaryPoints(:,1);

yBC = domainBoundaryPoints(:,2);


% 边界条件值 (这里假设边界温度为常温)
CBC =50*ones(length(xBC),1);
tBC = Tmax*rand(length(xBC),1);
dlX = dlarray(x_c','CB');
dlY = dlarray(y_c','CB');
dlT = dlarray(t_c','CB');
dlX0 = dlarray(x0','CB');
dlY0 = dlarray(y0','CB');
dlT0 = dlarray(t0','CB');
dlC0 = dlarray(C0','CB');


dlXBC = dlarray(xBC','CB');
dlYBC = dlarray(yBC','CB');
dlTBC = dlarray(tBC','CB');
dlCBC = dlarray(CBC','CB');
%% 建立神经网络
numLayers = 4;
numNeurons = 50;
layers = layerGraph();
layers = addLayers(layers, featureInputLayer(3,"Name","input"));

for i = 1:numLayers
    fcName = "fc" + i;
    actName = "tanh" + i;
    layers = addLayers(layers, fullyConnectedLayer(numNeurons,"Name",fcName));
    layers = addLayers(layers, tanhLayer("Name",actName));
    if i == 1
        layers = connectLayers(layers, "input", fcName);
    else
        layers = connectLayers(layers, "tanh" + (i-1), fcName);
    end
    layers = connectLayers(layers, fcName, actName);
end

layers = addLayers(layers, fullyConnectedLayer(1,"Name","output"));
layers = connectLayers(layers, "tanh" + numLayers, "output");
net = dlnetwork(layers);



%% 训练
solverState = lbfgsState;
maxIter = 1000;
lossThreshold = 1e-4;
waitCount = 0;
maxWait = 500;
lossFcn = @(net) dlfeval(@modelLoss, net, dlX, dlY, dlT, dlX0, dlY0, dlT0, dlC0, dlXBC, dlYBC, dlTBC, dlCBC,D);
monitor = trainingProgressMonitor("Metrics", "Loss", "XLabel", "Iteration");

iteration = 0;
lossHistory = zeros(500);
while iteration < maxIter && ~monitor.Stop
    iteration = iteration + 1;
    [net, solverState] = lbfgsupdate(net, lossFcn, solverState);
    monitor.Progress = 100 * iteration / maxIter;
    recordMetrics(monitor, iteration, Loss=solverState.Loss);

    if solverState.Loss < lossThreshold
        waitCount = waitCount + 1;
        if waitCount >= maxWait
            break;
        end
    else
        waitCount = 0;
    end

    if solverState.LineSearchStatus == "failed"
        break;
    end
    lossHistory(iteration) = extractdata(solverState.Loss);
    if mod(iteration,10) ==0
    fprintf('iteration %d, Loss: %.4e\n', iteration, lossHistory(iteration));
    end
 end


%% 预测与后处理


filename = 'C_2D_Diffusion.gif';

    
    radius = 1;       % 圆的半径
    center = [0, 0];  % 圆心坐标
    n_boundary = 200;  % 边界节点数
    n_interior = 8000; % 内部节点数
    
    %% 方法1: 结构化节点生成（推荐）
    % fprintf('=== 方法1: 结构化节点生成 ===\n');
    % [nodes1, triangles1] = generate_structured_circle_nodes(radius, center, n_boundary);
    % plot_results(nodes1, triangles1, '结构化圆形节点划分');
    
    %% 方法2: 随机内部节点生成
    fprintf('\n=== 方法2: 随机内部节点生成 ===\n');
    [nodes2, triangles2] = generate_random_circle_nodes(radius, center, n_boundary, n_interior);
    % plot_results(nodes2, triangles2, '随机节点圆形划分');

snapshot_times = [0.0, 0.3, 0.6, 1.0];
t_samples = linspace(0, Tmax,100);
for k = 1:length(t_samples)
    t_now = t_samples(k);
     XX = nodes2(:,1);
    YY = nodes2(:,2);
    TT = t_now * ones(size(XX));

    Xgrid = reshape(XX,1,[]);
    Ygrid = reshape(YY,1,[]);
    Tgrid = reshape(TT,1,[]);
    XYT_dl = dlarray([Xgrid; Ygrid; Tgrid],'CB');

    C_pred = predict(net, XYT_dl);

    C_plot = reshape(extractdata(C_pred), 1, []);

  
    figure1 = figure;
    colormap('jet');
    axes1 = axes('Parent',figure1);
    set(gca,'xtick',[],'ytick',[],'xcolor','w','ycolor','w')

axis(axes1,'image');
LE=triangles2;
colorbar('peer',axes1,'eastoutside','FontSize',10);
 % set(gca,'CLim',[0,1]);
%  LE(sum(DATA(LE)>0.95,2)>=1,:)=[];
patch(XX(LE)',YY(LE)',C_plot(LE)','EdgeColor','interp');
axis off 

    fig = figure('visible','off');
    
    title(['温度场 at t = ', num2str(t_now, '%.2f')]);
  
  
    colormap(jet);
    colorbar;
    shading interp;

    frame = getframe(figure1);
    img = frame2im(frame);
    [A,map] = rgb2ind(img,256);
    if k == 1
        imwrite(A,map,filename,'gif','LoopCount',Inf,'DelayTime',0.04);
    else
        imwrite(A,map,filename,'gif','WriteMode','append','DelayTime',0.04);
    end
    close(figure1);

    % 輸出指定時刻的圖片
    if ismember(round(t_now, 2), snapshot_times)
         fig2 = figure;
        % surf(XX, YY, C_plot, 'EdgeColor', 'none');
        patch(XX(LE)',YY(LE)',C_plot(LE)','EdgeColor','interp');
        axis off
        
        title(['温度场 at t = ', num2str(t_now, '%.2f')]);
     
        colormap(jet);
        colorbar;
        shading interp;
        saveas(fig2, sprintf('C_2D_t%.2f.png', t_now));
        close(fig2);
        
    end
end
%% 损失函数
function [loss,gradients] = modelLoss(net,dlX,dlY,dlT,dlX0,dlY0,dlT0,dlC0,dlXb,dlYb,dlTb,dlCb,D)
XYZT = [dlX; dlY; dlT];
C = forward(net, XYZT);

dCdt = dlgradient(sum(C,'all'), dlT, 'EnableHigherDerivatives', true);
dCdx = dlgradient(sum(C,'all'), dlX, 'EnableHigherDerivatives', true);
dCdy = dlgradient(sum(C,'all'), dlY, 'EnableHigherDerivatives', true);
d2Cdx2 = dlgradient(sum(dCdx,'all'), dlX, 'EnableHigherDerivatives', true);
d2Cdy2 = dlgradient(sum(dCdy,'all'), dlY, 'EnableHigherDerivatives', true);

GE = dCdt - D * (d2Cdx2 + d2Cdy2);
mseF = mean(GE.^2);

C0_pred = forward(net, [dlX0; dlY0; dlT0]);
mse0 = mean((C0_pred - dlC0).^2);

Cb_pred = forward(net, [dlXb; dlYb; dlTb]);
mseb = mean((Cb_pred - dlCb).^2);

loss = 0.5*mseF + 0.02*mse0 + 0.03*mseb;
gradients = dlgradient(loss, net.Learnables);
end

function [nodes, triangles] = generate_random_circle_nodes(radius, center, n_boundary, n_interior)
    % 生成边界节点
    theta = linspace(0, 2*pi, n_boundary+1)';
    theta = theta(1:end-1);
    
    boundary_x = center(1) + radius * cos(theta);
    boundary_y = center(2) + radius * sin(theta);
    
    % 生成随机内部节点
    interior_x = [];
    interior_y = [];
    
    count = 0;
    max_attempts = n_interior * 10;
    
    while length(interior_x) < n_interior && count < max_attempts
        x_candidate = center(1) + (2*rand-1)*radius;
        y_candidate = center(2) + (2*rand-1)*radius;
        
        distance = sqrt((x_candidate-center(1))^2 + (y_candidate-center(2))^2);
        
        if distance <= radius
            interior_x = [interior_x; x_candidate];
            interior_y = [interior_y; y_candidate];
        end
        count = count + 1;
    end
    
    % 合并节点
    all_x = [boundary_x; interior_x];
    all_y = [boundary_y; interior_y];
    nodes = [all_x, all_y];
    
    % 三角剖分
    triangles = delaunay(nodes(:,1), nodes(:,2));
    
    fprintf('生成节点数: %d, 三角形数: %d\n', size(nodes,1), size(triangles,1));
end

