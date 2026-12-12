% Part 1: Binary classification - Animal vs Non-animal
% Time-resolved decoding of animal vs non-animal images (single subject, S12)

%%
clear all
load('S12_epoched.mat')

load('S12_epoched_eventlist.mat')

% load generic object concepts info
T=readtable('object_concepts.xlsx');  %% concept info

rng(40);
times=EEG_epoch.times;

%% Reformat data: trials x electrodes x time
data2 = permute(EEG_epoch.data, [3 1 2]);

%% Animal and Non-animal categories
% Animal class: animal + insect + bird
% Non-animal class: tool + fruit + vegetable + vehicle

% Find indices for each category from the concept table
animalLocs = find(strcmp(T.Bottom_upCategory_HumanRaters_, 'animal'));
insectLocs = find(strcmp(T.Bottom_upCategory_HumanRaters_, 'insect'));
birdLocs = find(strcmp(T.Bottom_upCategory_HumanRaters_, 'bird'));
toolLocs = find(strcmp(T.Bottom_upCategory_HumanRaters_, 'tool'));
fruitLocs = find(strcmp(T.Bottom_upCategory_HumanRaters_, 'fruit'));
vegLocs = find(strcmp(T.Bottom_upCategory_HumanRaters_, 'vegetable'));
vehicleLocs = find(strcmp(T.Bottom_upCategory_HumanRaters_, 'vehicle'));

% Combine into Animal and Non-animal groups
allCateg = struct();
allCateg.animal = unique([animalLocs; insectLocs; birdLocs]);
allCateg.nonanimal = unique([toolLocs; fruitLocs; vegLocs; vehicleLocs]);

% Find presentation indices for each category
[labelsOut2, indices2, objectNames2] = findPresentationIndices_LS(allCateg, T, neweventlist);

% Get trials of interest
data = data2(indices2, :, :);

[dataCell{1:2,2}] = deal('animal', 'nonanimal');
for i_conds = 1:2
    flagTrials = ismember(labelsOut2(:,2), i_conds);
    dataCell{i_conds,1} = single(data(flagTrials, :, :));
end

%% Equalize number of trials across categories
clear newdataCell
coi = 1:2;
minC = min(histc(labelsOut2(:,2), coi));

% Cap at 100 for computational efficiency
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
iterationX = 10;      % number of cross-validation iterations
testratio = 0.3;      % 70% training, 30% test
conditionM = 2;       % binary classification

% Downsample time points for efficiency
timeSamps = [1:2:length(times)]';
nTS = length(timeSamps);

% Cross-validation partitions
cvA = cvpartition(minC, 'HoldOut', testratio);
cvB = cvpartition(minC, 'HoldOut', testratio);

%% Parameters for pseudo-averaging
nPseudo = 5;          % Number of pseudo-averages
trialsPerPseudo = floor(minC * testratio / nPseudo);  % Trials per pseudo-average
averagetest = 1;      % Enable pseudo-averaging

%% Parameters for permutation testing
nPerm = 5;            % Number of permutations 

% Initialize result matrices
DA = nan(iterationX, conditionM, conditionM, nTS);
DA_sh = nan(iterationX, nPerm, conditionM, conditionM, nTS);  % For null distribution

%% Main decoding loop with cross-validation, normalization, and permutations
for iterX = 1:iterationX
    
    % Shuffle data at each iteration
    clear pseudoData
    for condIndex = 1:conditionM
        conditionMatrix = newdataCell{condIndex, 1};
        
        % Number of trials in the condition
        rawTrialNumber = size(conditionMatrix, 1);

        % randomly permuted trials in the condition matrix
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
            
            %% Extract training data
            trainingdataA = double(squeeze(pseudoData(condA, traintrial_idx_A, :, timeSamps(timeT,1))));
            trainingdataB = double(squeeze(pseudoData(condB, traintrial_idx_B, :, timeSamps(timeT,1))));
            trainingdata = [trainingdataA; trainingdataB];
            
            %% Normalization (z-score across features)
            % Calculate mean and std from training data only
            train_mean = mean(trainingdata);
            train_std = std(trainingdata);
            train_std(train_std == 0) = 1;  % Avoid division by zero
            trainingdata_norm = (trainingdata - train_mean) ./ train_std;
            
            labels_train = [ones(size(trainingdataA,1),1); 2*ones(size(trainingdataB,1),1)];
            
            %% Train model on normalized data
            model = fitcsvm(trainingdata_norm, labels_train, 'KernelFunction', 'linear', 'BoxConstraint', 1);
            
            %% Extract testing data with pseudo-averaging
            testingdataA_raw = double(squeeze(pseudoData(condA, testtrial_idx_A, :, timeSamps(timeT,1))));
            testingdataB_raw = double(squeeze(pseudoData(condB, testtrial_idx_B, :, timeSamps(timeT,1))));
            
            % Pseudo-averaging
            if averagetest == 1
                % Reshape and average across pseudo-averages
                nTrialsA = size(testingdataA_raw, 1);
                nTrialsB = size(testingdataB_raw, 1);
                
                % Ensure we have enough trials for the specified number of pseudo-averages
                nPseudo_actual = min(nPseudo, floor(nTrialsA / trialsPerPseudo));
                nPseudo_actual = min(nPseudo_actual, floor(nTrialsB / trialsPerPseudo));
                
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
            
            testingdata = [testingdataA; testingdataB];
            
            % Apply same normalization as training (using training statistics)
            testingdata_norm = (testingdata - train_mean) ./ train_std;
            
            labels_test = [ones(size(testingdataA,1),1); 2*ones(size(testingdataB,1),1)];
            
            %% Test model on original (non-permuted) data
            [predicted_labels, ~] = predict(model, testingdata_norm);
            accuracy = mean(predicted_labels == labels_test) * 100;
            DA(iterX, condB, condA, timeT) = accuracy;
            
            %% Permutation testing
            for perm = 1:nPerm
                % Shuffle test labels
                labels_test_shuffled = labels_test(randperm(length(labels_test)));
                
                % Test model on shuffled labels
                [predicted_labels_sh, ~] = predict(model, testingdata_norm);
                accuracy_sh = mean(predicted_labels_sh == labels_test_shuffled) * 100;
                
                DA_sh(iterX, perm, condB, condA, timeT) = accuracy_sh;
            end
            
            clear testingdata testingdataA testingdataB trainingdata
        end
    end
    fprintf('Iteration %d/%d done\n', iterX, iterationX);
end

%% MANUAL CI COMPUTATION & PLOT 

% Original accuracy
DA_spec = squeeze(DA(:, 2, 1, :));  % [iterations × timepoints]
accuracyTime = mean(DA_spec, 1);     % mean across iterations (1 × timepoints)

% Reshape DA_sh properly
DA_sh_spec = squeeze(DA_sh(:, :, 2, 1, :));  % [iterations x permutations x timepoints]
[nIter, nPerm, nTime] = size(DA_sh_spec);

% Flatten across iterations AND permutations
DA_sh_flat = reshape(DA_sh_spec, nIter * nPerm, nTime);

% Compute CI
DA_sh_lower = prctile(DA_sh_flat, 2.5, 1);
DA_sh_upper = prctile(DA_sh_flat, 97.5, 1);
DA_sh_mean = mean(DA_sh_flat, 1);



%% Force all vectors to be row vectors explicitly
timeVec = times(timeSamps);           % Start with column
timeVec = timeVec(:)';                % Force row vector (1×88)

accuracyTime = accuracyTime(:)';      % Force row vector (1×88)
DA_sh_mean = DA_sh_mean(:)';    % Force row vector (1×88)
DA_sh_lower = DA_sh_lower(:)';  % Force row vector (1×88)
DA_sh_upper = DA_sh_upper(:)';  % Force row vector (1×88)

% Create x_fill and y_fill using row vectors
x_fill = [timeVec, fliplr(timeVec)];     % Now 1×176
y_fill = [DA_sh_lower, fliplr(DA_sh_upper)]; % 1×176


% Create figure
figure('Position', [100, 100, 800, 600]);
hold on;

% Draw shaded area
fill(x_fill, y_fill, [0.7 0.7 0.8], 'EdgeColor', 'none', 'FaceAlpha', 0.5);

% Plot lines
plot(timeVec, accuracyTime, 'r-', 'LineWidth', 2.5);
plot(timeVec, DA_sh_mean, 'k-', 'LineWidth', 1.5);
plot(timeVec, 50 * ones(size(timeVec)), 'k--', 'LineWidth', 1.5);

% Formatting
xlim([-100, 600]);
ylim([0, 100]);
xlabel('Time (ms)', 'FontSize', 12);
ylabel('Decoding accuracy (%)', 'FontSize', 12);
title('Part 1: Animal vs Non-animal Decoding', 'FontSize', 14);
legend({'95% CI (permutation)', 'Original accuracy', 'Permutation mean', 'Chance'}, ...
       'Location', 'best');
grid on;
hold off;

%% Save results
save('Part1_DA.mat', 'DA');
save('Part1_DA_sh.mat', 'DA_sh');

disp('complete!');