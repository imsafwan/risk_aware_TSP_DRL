import os
import time
from tqdm import tqdm
import torch
import math
from torch.utils.data import DataLoader
from torch.nn import DataParallel
from termcolor import colored, cprint
from nets.attention_model_modified_v4 import set_decode_type
from utils.log_utils import log_values
from utils import move_to


def get_inner_model(model):
    if isinstance(model, DataParallel):
        return model.module
    else:
        return model


def validate(model, dataset, opts):
    # Validate
    print('Validating...')
    cost,_ = rollout(model, dataset, opts)
    avg_cost = cost.mean()
    print('Validation overall avg_cost: {} +- {}'.format(
        avg_cost, torch.std(cost) / math.sqrt(len(cost))))

    return avg_cost


def rollout(model, dataset, opts):
    # Put in greedy evaluation mode!
    set_decode_type(model, "greedy")
    model.eval()

    def eval_model_bat(bat):
        with torch.no_grad():
            cost, _, risk = model(move_to(bat, opts.device))  # Assume model returns cost and risk
        return cost.data.cpu(), risk.data.cpu()
    
    total_samples = len(dataset)
    batches = math.ceil(total_samples / opts.eval_batch_size)
    print(f'There are {batches} batches.')
    
    costs, risks = zip(*[
        eval_model_bat(bat)
        for bat
        in tqdm(DataLoader(dataset, batch_size=opts.eval_batch_size, num_workers=0), disable=opts.no_progress_bar)
    ])
    
    return torch.cat(costs, 0), torch.cat(risks, 0)


def clip_grad_norms(param_groups, max_norm=math.inf):
    """
    Clips the norms for all param groups to max_norm and returns gradient norms before clipping
    :param optimizer:
    :param max_norm:
    :param gradient_norms_log:
    :return: grad_norms, clipped_grad_norms: list with (clipped) gradient norms per group
    """
    grad_norms = [
        torch.nn.utils.clip_grad_norm_(
            group['params'],
            max_norm if max_norm > 0 else math.inf,  # Inf so no clipping but still call to calc
            norm_type=2
        )
        for group in param_groups
    ]
    grad_norms_clipped = [min(g_norm, max_norm) for g_norm in grad_norms] if max_norm > 0 else grad_norms
    return grad_norms, grad_norms_clipped


def train_epoch(model, optimizer, baseline, lr_scheduler, epoch, val_dataset, problem, tb_logger, opts, running_stats):
    cprint("Start train epoch {}, lr={} for run {}".format(epoch, optimizer.param_groups[0]['lr'], opts.run_name), 'red', attrs = ['bold'])
    step = epoch * (opts.epoch_size // opts.batch_size)
    
    
    if not opts.no_tensorboard:
        tb_logger.log_value('learnrate_pg0', optimizer.param_groups[0]['lr'], step)

    # Generate new training data for each epoch
    
    training_dataset = baseline.wrap_dataset(problem.make_dataset(
        uav_graph_size = opts.uav_graph_size, ugv_graph_size = opts.ugv_graph_size,  num_samples = opts.epoch_size))
    
    training_dataloader = DataLoader(training_dataset, batch_size=opts.batch_size, num_workers=0)
    
   
    # Put model in train mode!
    model.train()
    set_decode_type(model, "sampling")
    
    
    start_time = time.time()
    for batch_id, batch in enumerate(tqdm(training_dataloader, disable=opts.no_progress_bar)):
        
        eps_start_time = time.time()
        train_batch(
            model,
            optimizer,
            baseline,
            epoch,
            batch_id,
            step,
            batch,
            tb_logger,
            opts,
            running_stats
        )

        step += 1
        print('\n Episode time ----->',time.time() - eps_start_time)

    epoch_duration = time.time() - start_time
    print('\n Epoch time --------->', epoch_duration)
    print("Finished epoch {}, took {} s".format(epoch, time.strftime('%H:%M:%S', time.gmtime(epoch_duration))))

    if (opts.checkpoint_epochs != 0 and epoch % opts.checkpoint_epochs == 0) or epoch == opts.n_epochs - 1:
        print('Saving model and state...')
        torch.save(
            {
                'model': get_inner_model(model).state_dict(),
                'optimizer': optimizer.state_dict(),
                'rng_state': torch.get_rng_state(),
                'cuda_rng_state': torch.cuda.get_rng_state_all(),
                'baseline': baseline.state_dict()
            },
            os.path.join(opts.save_dir, 'epoch-{}.pt'.format(epoch))
        )

    avg_reward = validate(model, val_dataset, opts)

    if not opts.no_tensorboard:
        tb_logger.log_value('val_avg_reward', avg_reward, step)

    baseline.epoch_callback(model, epoch)

    # lr_scheduler should be called at end of epoch
    lr_scheduler.step()



def train_batch(
        model,
        optimizer,
        baseline,
        epoch,
        batch_id,
        step,
        batch,
        tb_logger,
        opts,
        running_stats
):
    # Unwrap the batch and move data to the device
    x, bl_val_cost, bl_val_risk = baseline.unwrap_batch(batch)
    x = move_to(x, opts.device)
    
    bl_val_cost = move_to(bl_val_cost, opts.device) if bl_val_cost is not None else None
    bl_val_risk = move_to(bl_val_risk, opts.device) if bl_val_risk is not None else None

    # Evaluate model, get costs, log probabilities, and negative log-likelihoods
    cost, log_likelihood, risk = model(x)
    
    
    # Print batch statistics
    cprint('Batch 1 score in an episode ------> {} '.format(cost[0]), 'green', attrs=['bold'])
    cprint('Avg batch score in an episode ------> {} '.format(torch.mean(cost)), 'blue', attrs=['bold'])
    cprint('Avg batch risk in an episode ------> {} '.format(torch.mean(risk)), 'red', attrs=['bold'])

    # Evaluate baseline, get baseline loss if any (only for critic)
    bl_val_cost, bl_loss, bl_val_risk = baseline.eval(x, cost) if bl_val_cost is None else (bl_val_cost, 0, bl_val_risk)

    # Initialize Lagrange multiplier (if not done elsewhere)
    if 'lambda_' not in opts:
        opts.lambda_ = torch.tensor(1.0, requires_grad=True, device=opts.device)

    # Calculate the risk return and baseline
    risk_return = risk
    risk_baseline = bl_val_risk if bl_val_risk is not None else risk.mean()

    # Compute the risk gradient
    risk_gradient = (risk_return - risk_baseline) * log_likelihood
    risk_loss = opts.lambda_ * risk_gradient.mean()
    
    
    

    # Calculate REINFORCE loss (objective function gradient)
    reinforce_loss = ((cost - bl_val_cost) * log_likelihood).mean()

    
    
    #print(reinforce_loss,  risk_loss)
    
    
    with torch.no_grad():
        running_stats.update_reinforce_loss(reinforce_loss.detach())
        running_stats.update_risk_loss(risk_loss.detach())
        
    
    # Normalize the losses (but do not detach from the graph)
    normalized_reinforce_loss = running_stats.normalize(reinforce_loss, running_stats.reinforce_loss_mean, running_stats.reinforce_loss_var)
    normalized_risk_loss = running_stats.normalize(risk_loss, running_stats.risk_loss_mean, running_stats.risk_loss_var)
    
    loss = normalized_reinforce_loss + normalized_risk_loss 

    # Combine all losses
    #loss = (reinforce_loss)/100 + risk_loss #+ velocity_loss reinforce_loss  + bl_loss + 

    # Perform backward pass and optimization step
    optimizer.zero_grad()
    loss.backward()
   

    # Update lambda with gradient ascent
    with torch.no_grad():
        risk_threshold = opts.risk_threshold
        risk_loss_value = torch.mean(risk_return) - risk_threshold
        opts.lambda_ += opts.lambda_lr * risk_loss_value.item()
        opts.lambda_.clamp_(min=0)  # Ensure lambda remains non-negative

    # Clip gradient norms and get (clipped) gradient norms for logging
    grad_norms = clip_grad_norms(optimizer.param_groups, opts.max_grad_norm)
    optimizer.step()
    
    
    
    # Logging
    if step % int(opts.log_step) == 0:
       log_values(cost, grad_norms, epoch, batch_id, step,
                normalized_reinforce_loss, bl_loss, tb_logger, opts,
               risk_return=risk_return, risk_baseline=risk_baseline,
               risk_loss=normalized_risk_loss, lambda_=opts.lambda_)
    
    

    
        
    
    
        
        
