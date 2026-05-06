clear all
clc
load classification_result_L.mat
figure(1)
plot(result_list)
load classification_result_R.mat
figure(2)
plot(result_list)
load classification_results.mat
figure(3)
plot(result_list)
