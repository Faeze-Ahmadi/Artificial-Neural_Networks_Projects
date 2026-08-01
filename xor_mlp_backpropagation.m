clc;
clear;
close all;

% inputs
X = [0 0 1 1;
     0 1 0 1];     

D = [0 1 1 0];     

% parameters
eta = 0.1;         
epochs = 5000;

% hidden layer 
Wh = randn(2,2);   
bh = randn(2,1);  

% output layer 
Wo = randn(1,2);
bo = randn(1,1);

E = zeros(1,epochs);   % error history

%  train
for ep = 1:epochs
    total_error = 0;
    
    for p = 1:4
        
        % forward pass
        x = X(:,p);
        d = D(p);
        
        vh = Wh*x + bh;
        h  = tansig(vh);
        
        vo = Wo*h + bo;
        y  = tansig(vo);
        
        % error
        e = d - y;
        total_error = total_error + 0.5*e^2;
        
        % backpropagation
        delta_o = e*(1 - y^2);
        delta_h = (1 - h.^2).*(Wo'*delta_o);
        
        % weight update 
        Wo = Wo + eta*delta_o*h';
        bo = bo + eta*delta_o;
        
        Wh = Wh + eta*delta_h*x';
        bh = bh + eta*delta_h;
    end
    
    E(ep) = total_error;
end

%  print inputs and outputs
disp(' Inputs        Network Output');
for p = 1:4
    vh = Wh*X(:,p) + bh;
    h  = tansig(vh);
    vo = Wo*h + bo;
    y  = tansig(vo);
    
    fprintf('%d %d   -->   %.4f\n',X(1,p),X(2,p),y);
end

%  error plot
figure;
plot(E,'LineWidth',2);
xlabel('Epoch');
ylabel('Error');
title('Training Error vs Epoch');
grid on;


%  3D output plot
[x1,x2] = meshgrid(0:0.05:1,0:0.05:1);
z = zeros(size(x1));

for i = 1:size(x1,1)
    for j = 1:size(x1,2)
        x = [x1(i,j); x2(i,j)];
        h = tansig(Wh*x + bh);
        z(i,j) = tansig(Wo*h + bo);
    end
end

figure;
surf(x1,x2,z);
xlabel('x1');
ylabel('x2');
zlabel('output');
title('MLP output surface for XOR');
