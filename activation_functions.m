x = -5:0.1:5;

sigmoid = 1 ./ (1 + exp(-x));
gaussian = exp(-x.^2);

figure

subplot(2,1,1)
plot(x, sigmoid)
title('Sigmoid Function')

subplot(2,1,2)
plot(x, gaussian)
title('Gaussian Function')
