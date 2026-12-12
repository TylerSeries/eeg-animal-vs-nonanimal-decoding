% Part 2A(i): Binary classification - Animal vs Non-animal
% POSTERIOR ELECTRODES ONLY

clear all
load('S12_epoched.mat')
load('S12_epoched_eventlist.mat')
T = readtable('object_concepts.xlsx');

rng(40);
times = EEG_epoch.times;

%% Reformat data: trials x electrodes x time
data2 = permute(EEG_epoch.data, [3 1 2]);

%% Select only posterior electrodes
% Based on actiCAP figure - posterior electrodes include:
% [PO7, PO3, POz, PO4, PO8, O1, Oz, O2, Iz] no Iz
posterior_electrodes = [16, 17, 18, 45, 46, 47, 48, 49];
data2 = data2(:, posterior_electrodes, :);

%% Define Animal and Non-animal categories
animalLocs = find(strcmp(T.Bottom_upCategory_HumanRaters_, 'animal'));
insectLocs = find(strcmp(T.Bottom_upCategory_HumanRaters_, 'insect'));
birdLocs = find(strcmp(T.Bottom_upCategory_HumanRaters_, 'bird'));
toolLocs = find(strcmp(T.Bottom_upCategory_HumanRaters_, 'tool'));
fruitLocs = find(strcmp(T.Bottom_upCategory_HumanRaters_, 'fruit'));
vegLocs = find(strcmp(T.Bottom_upCategory_HumanRaters_, 'vegetable'));
vehicleLocs = find(strcmp(T.Bottom_upCategory_HumanRaters_, 'vehicle'));

allCateg = struct();
allCateg.animal = unique([animalLocs; insectLocs; birdLocs]);
allCateg.nonanimal = unique([toolLocs; fruitLocs; vegLocs; vehicleLocs]);

[labelsOut2, indices2, objectNames2] = findPresentationIndices_LS(allCateg, T, neweventlist);

data = data2(indices2, :, :);

[dataCell{1:2,2}] = deal('animal', 'nonanimal');
for i_conds = 1:2
    flagTrials = ismember(labelsOut2(:,2), i_conds);
    dataCell{i_conds,1} = single(data(flagTrials, :, :));
end

%% Equalize number of trials
clear newdataCell
coi = 1:2;
minC = min(histc(labelsOut2(:,2), coi));
if minC > 100
    minC = 100;
end

[newdataCell{1:2,2}] = deal('animal', 'nonanimal');
for cond2eq = 1:length(coi)
    origdata = dataCell{coi(cond2eq),1};
    subdata = origdata(randperm(size(origdata,1), minC), :, :);
    newdataCell{cond2eq,1} = subdata;
end

%% Parameters
iterationX = 10;
testratio = 0.3;
conditionM = 2;
timeSamps = [1:2:length(times)]';
nTS = length(timeSamps);

cvA = cvpartition(minC, 'HoldOut', testratio);
cvB = cvpartition(minC, 'HoldOut', testratio);

% Pseudo-averaging
nPseudo = 5;
trialsPerPseudo = floor(minC * testratio / nPseudo);
averagetest = 1;

% Permutation testing
nPerm = 5;

DA = nan(iterationX, conditionM, conditionM, nTS);
DA_sh = nan(iterationX, nPerm, conditionM, conditionM, nTS);

%% Main decoding loop
for iterX = 1:iterationX
    clear pseudoData
    for condIndex = 1:conditionM
        conditionMatrix = newdataCell{condIndex, 1};
        rawTrialNumber = size(conditionMatrix, 1);
        pseudoData(condIndex, :, :, :) = conditionMatrix(randperm(rawTrialNumber), :, :);
    end
    
    traintrial_idx_A = training(cvA);
    testtrial_idx_A = test(cvA);
    traintrial_idx_B = training(cvB);
    testtrial_idx_B = test(cvB);
    
    for pair = nchoosek(1:conditionM, 2)'
        condA = pair(1);
        condB = pair(2);
        
        for timeT = 1:nTS
            trainingdataA = double(squeeze(pseudoData(condA, traintrial_idx_A, :, timeSamps(timeT,1))));
            trainingdataB = double(squeeze(pseudoData(condB, traintrial_idx_B, :, timeSamps(timeT,1))));
            trainingdata = [trainingdataA; trainingdataB];
            
            % Normalization
            train_mean = mean(trainingdata);
            train_std = std(trainingdata);
            train_std(train_std == 0) = 1;
            trainingdata_norm = (trainingdata - train_mean) ./ train_std;
            
            labels_train = [ones(size(trainingdataA,1),1); 2*ones(size(trainingdataB,1),1)];
            model = fitcsvm(trainingdata_norm, labels_train, 'KernelFunction', 'linear', 'BoxConstraint', 1);
            
            % Testing with pseudo-averaging
            testingdataA_raw = double(squeeze(pseudoData(condA, testtrial_idx_A, :, timeSamps(timeT,1))));
            testingdataB_raw = double(squeeze(pseudoData(condB, testtrial_idx_B, :, timeSamps(timeT,1))));
            
            if averagetest == 1
                nTrialsA = size(testingdataA_raw, 1);
                nTrialsB = size(testingdataB_raw, 1);
                nPseudo_actual = min(nPseudo, floor(nTrialsA / trialsPerPseudo));
                nPseudo_actual = min(nPseudo_actual, floor(nTrialsB / trialsPerPseudo));
                
                if nPseudo_actual > 0
                    testingdataA = zeros(nPseudo_actual, size(testingdataA_raw, 2));
                    testingdataB = zeros(nPseudo_actual, size(testingdataB_raw, 2));
                    
                    for ps = 1:nPseudo_actual
                        idx_start = (ps-1)*trialsPerPseudo + 1;
                        idx_end = ps*trialsPerPseudo;
                        testingdataA(ps,:) = nanmean(testingdataA_raw(idx_start:idx_end, :), 1);
                        testingdataB(ps,:) = nanmean(testingdataB_raw(idx_start:idx_end, :), 1);
                    end
                else
                    testingdataA = testingdataA_raw;
                    testingdataB = testingdataB_raw;
                end
            else
                testingdataA = testingdataA_raw;
                testingdataB = testingdataB_raw;
            end
            
            testingdata = [testingdataA; testingdataB];
            testingdata_norm = (testingdata - train_mean) ./ train_std;
            labels_test = [ones(size(testingdataA,1),1); 2*ones(size(testingdataB,1),1)];
            
            % Original accuracy
            [predicted_labels, ~] = predict(model, testingdata_norm);
            accuracy = mean(predicted_labels == labels_test) * 100;
            DA(iterX, condB, condA, timeT) = accuracy;
            
            % Permutation testing
            for perm = 1:nPerm
                labels_test_shuffled = labels_test(randperm(length(labels_test)));
                [predicted_labels_sh, ~] = predict(model, testingdata_norm);
                accuracy_sh = mean(predicted_labels_sh == labels_test_shuffled) * 100;
                DA_sh(iterX, perm, condB, condA, timeT) = accuracy_sh;
            end
        end
    end
    fprintf('Posterior - Iteration %d/%d done\n', iterX, iterationX);
end

%% Calculate and plot results 
% Original accuracy
DA_spec = squeeze(DA(:, 2, 1, :));
accuracyTime = mean(DA_spec, 1);

% Permutation distribution - correct flattening
DA_sh_spec = squeeze(DA_sh(:, :, 2, 1, :));
[nIter, nPerm, nTime] = size(DA_sh_spec);
DA_sh_flat = reshape(DA_sh_spec, nIter * nPerm, nTime);

% Compute percentiles for each time point
DA_sh_lower = prctile(DA_sh_flat, 2.5, 1);
DA_sh_upper = prctile(DA_sh_flat, 97.5, 1);
DA_sh_mean = mean(DA_sh_flat, 1);

% Force row vectors
timeVec = reshape(times(timeSamps), 1, []);
accuracyTime = accuracyTime(:)';
DA_sh_mean = DA_sh_mean(:)';
DA_sh_lower = DA_sh_lower(:)';
DA_sh_upper = DA_sh_upper(:)';

% Fill vectors for the permutation interval
x_fill = [timeVec, fliplr(timeVec)];
y_fill = [DA_sh_lower, fliplr(DA_sh_upper)];
if length(x_fill) ~= length(y_fill)
    error('Length mismatch: x_fill has %d elements, y_fill has %d elements', length(x_fill), length(y_fill));
end

% Plot
figure('Position', [100, 100, 800, 600]);
hold on;
fill(x_fill, y_fill, [0.7 0.7 0.8], 'EdgeColor', 'none', 'FaceAlpha', 0.5);
plot(timeVec, accuracyTime, 'r-', 'LineWidth', 2.5);
plot(timeVec, DA_sh_mean, 'k-', 'LineWidth', 1.5);
plot(timeVec, 50 * ones(size(timeVec)), 'k--', 'LineWidth', 1.5);

xlim([-100, 600]);
ylim([0, 100]);
xlabel('Time (ms)', 'FontSize', 12);
ylabel('Decoding accuracy (%)', 'FontSize', 12);
title('Part 2A(i): Posterior Electrodes - Animal vs Non-animal', 'FontSize', 14);
legend({'95% CI (permutation)', 'Original accuracy', 'Permutation mean', 'Chance'}, 'Location', 'best');
grid on;
hold off;

% Save results
save('Part2_Posterior_DA.mat', 'DA');
save('Part2_Posterior_DA_sh.mat', 'DA_sh');

disp('complete');