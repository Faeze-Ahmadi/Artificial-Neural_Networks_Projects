clc; clear; close all;

x = linspace(-6,6,400);
t = sin(x) + x.*cos(3*x);

x = x(:)';
t = t(:)';

hidden_neurons = [5 10 20];

figure;
for i = 1:length(hidden_neurons)

    net = fitnet(hidden_neurons(i),'trainlm');

    net.divideParam.trainRatio = 0.7;
    net.divideParam.valRatio   = 0.15;
    net.divideParam.testRatio  = 0.15;

    net = train(net,x,t);

    y = net(x);

    subplot(3,1,i)
    plot(x,t,'b','LineWidth',1.5); hold on;
    plot(x,y,'r--','LineWidth',1.5);
    grid on;
    title(['Hidden Neurons = ' num2str(hidden_neurons(i))])
    legend('Original Function','Neural Network Output')
end
