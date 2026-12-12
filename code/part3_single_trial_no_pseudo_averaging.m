% Part 3: Binary classification - Animal vs Non-animal
% WITHOUT pseudo-averaging (single trials)


clear all
load('S12_epoched.mat')
load('S12_epoched_eventlist.mat')
T = readtable('object_concepts.xlsx');

rng(40);
times = EEG_epoch.times;

%% Reformat data
data2 = permute(EEG_epoch.data, [3 1 2]);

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

% Single-trial test: no pseudo-averaging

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
            
            % Single trials (no pseudo-averaging)
            testingdataA = double(squeeze(pseudoData(condA, testtrial_idx_A, :, timeSamps(timeT,1))));
            testingdataB = double(squeeze(pseudoData(condB, testtrial_idx_B, :, timeSamps(timeT,1))));
            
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
    fprintf('No pseudo-averaging - Iteration %d/%d done\n', iterX, iterationX);
end

%% Calculate and plot results

% Original accuracy
DA_spec = squeeze(DA(:, 2, 1, :));              % [iterations × timepoints]
accuracyTime = mean(DA_spec, 1);                % [1 × timepoints]

% Permutation distribution - correct flattening
DA_sh_spec = squeeze(DA_sh(:, :, 2, 1, :));     % [iterations × permutations × timepoints]
[nIter, nPerm, nTime] = size(DA_sh_spec);

% Flatten across iterations and permutations
DA_sh_flat = reshape(DA_sh_spec, nIter * nPerm, nTime);  % [(iter*perm) × timepoints]

% Compute percentiles for each time point separately
DA_sh_lower = prctile(DA_sh_flat, 2.5, 1);      % [1 × timepoints]
DA_sh_upper = prctile(DA_sh_flat, 97.5, 1);     % [1 × timepoints]
DA_sh_mean = mean(DA_sh_flat, 1);                % [1 × timepoints]

% Force all vectors to be row vectors
timeVec = times(timeSamps);                     % Start with column
timeVec = timeVec(:)';                          % Force row vector
accuracyTime = accuracyTime(:)';                % Force row vector
DA_sh_mean = DA_sh_mean(:)';                    % Force row vector
DA_sh_lower = DA_sh_lower(:)';                  % Force row vector
DA_sh_upper = DA_sh_upper(:)';                  % Force row vector

% Create fill vectors
x_fill = [timeVec, fliplr(timeVec)];            % [1 × 176]
y_fill = [DA_sh_lower, fliplr(DA_sh_upper)];    % [1 × 176]

% Check lengths before plotting
fprintf('x_fill length: %d\n', length(x_fill));
fprintf('y_fill length: %d\n', length(y_fill));

if length(x_fill) == length(y_fill)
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
    title('Part 3: No Pseudo-averaging - Animal vs Non-animal (Single Trials)', 'FontSize', 14);
    legend({'95% CI (permutation)', 'Original accuracy', 'Permutation mean', 'Chance'}, 'Location', 'best');
    grid on;
    hold off;
else
    error('Length mismatch: x_fill has %d, y_fill has %d', length(x_fill), length(y_fill));
end

%% Save results
save('Part3_DA.mat', 'DA');
save('Part3_DA_sh.mat', 'DA_sh');

disp('Part 3 complete');