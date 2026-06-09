import pandas as pd

def log_values(cost, grad_norms, epoch, batch_id, step,
                reinforce_loss, bl_loss, tb_logger, opts,
               risk_return=None, risk_baseline=None, risk_loss=None, lambda_=None):
    
    avg_cost = cost.mean().item()
    grad_norms, grad_norms_clipped = grad_norms

    # Log values to screen
    print('epoch: {}, train_batch_id: {}, avg_cost: {}'.format(epoch, batch_id, avg_cost))
    print('grad_norm: {}, clipped: {}'.format(grad_norms[0], grad_norms_clipped[0]))

    # Log values to tensorboard
    if not opts.no_tensorboard:
        tb_logger.log_value('avg_cost', avg_cost, step)
        tb_logger.log_value('reinforce_loss', reinforce_loss.item(), step)
        tb_logger.log_value('grad_norm', grad_norms[0], step)
        tb_logger.log_value('grad_norm_clipped', grad_norms_clipped[0], step)

        if opts.baseline == 'critic':
            tb_logger.log_value('critic_loss', bl_loss.item(), step)
            tb_logger.log_value('critic_grad_norm', grad_norms[1], step)
            tb_logger.log_value('critic_grad_norm_clipped', grad_norms_clipped[1], step)

        # Log risk-related values
        if risk_return is not None:
            tb_logger.log_value('risk_return', risk_return.mean().item(), step)
        #if risk_baseline is not None:
            #tb_logger.log_value('risk_baseline', risk_baseline.mean().item(), step)
        if risk_loss is not None:
            tb_logger.log_value('risk_loss', risk_loss.item(), step)
        if lambda_ is not None:
            tb_logger.log_value('lambda', lambda_.item(), step)
